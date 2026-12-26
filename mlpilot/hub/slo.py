"""Reliability targets for prediction endpoints: service-level objectives (SLOs), error budgets, burn-rate
alerts, capacity planning and cost per 1,000 requests, all from the requests the Hub serves.

A deployment's ``config["slo"]`` may set:

* ``latency_ms`` (300) and ``latency_target`` (0.99): 99% of successful requests answered within 300 ms
* ``availability_target`` (0.995): 99.5% of requests without a server error (5xx)
* ``window_days`` (30): the period the targets and budgets cover

The **error budget** is the bad requests the target allows in the window (0.5% of requests for 99.5%). The
**burn rate** is how fast it is being used: 1 means it runs out exactly at the end of the window, 14.4 means a
30-day budget would be gone in about 2 days. Alerts follow the multi-window rule from the Google SRE workbook:
a fast burn (over 14.4 in the last hour *and* the last 5 minutes) is critical, a slow burn (over 6 in the last
6 hours *and* the last 30 minutes) is high, so a short blip doesn't page anyone.
"""

from __future__ import annotations

import datetime as dt
import math
import os
from collections import Counter

from sqlalchemy import case, func, select

from .db import Alert, Deployment, RequestLog, utcnow

DEFAULT = {"latency_ms": 300.0, "latency_target": 0.99, "availability_target": 0.995, "window_days": 30}
FAST, SLOW = 14.4, 6.0
LIVE = ("active", "canary", "shadow", "paused")


def slo_of(x: Deployment) -> dict:
    raw = dict((x.config or {}).get("slo") or {})
    out = {**DEFAULT, **{k: raw[k] for k in DEFAULT if raw.get(k) is not None}}
    out["custom"] = bool(raw)
    return out


def _aware(t):
    return t.replace(tzinfo=dt.timezone.utc) if t is not None and t.tzinfo is None else t


def _counts(session, dep_id: str, since, latency_ms: float) -> tuple[int, int, int]:
    """(requests, server errors, slow successful requests) since ``since``."""
    q = select(func.count(RequestLog.id),
               func.sum(case((RequestLog.status >= 500, 1), else_=0)),
               func.sum(case(((RequestLog.status < 500) & (RequestLog.latency_ms > latency_ms), 1), else_=0))
               ).where(RequestLog.deployment_id == dep_id, RequestLog.ts >= since)
    total, errors, slow = session.execute(q).one()
    return int(total or 0), int(errors or 0), int(slow or 0)


def _burn(bad: int, total: int, target: float) -> float | None:
    if total == 0:
        return None
    return (bad / total) / max(1e-9, 1 - target)


def _pcts(session, dep_id: str, since, limit: int = 50_000) -> dict:
    vals = sorted(v for (v,) in session.execute(
        select(RequestLog.latency_ms).where(RequestLog.deployment_id == dep_id, RequestLog.ts >= since, RequestLog.status < 500)
        .order_by(RequestLog.ts.desc()).limit(limit)))
    if not vals:
        return {"p50": None, "p95": None, "p99": None}
    pick = lambda q: round(vals[min(len(vals) - 1, int(q * (len(vals) - 1)))], 1)   # noqa: E731
    return {"p50": pick(0.5), "p95": pick(0.95), "p99": pick(0.99)}


def evaluate(session, x: Deployment, *, now=None) -> dict:
    """SLIs, error budgets and burn rates of one deployment."""
    now = now or utcnow()
    slo = slo_of(x)
    start = now - dt.timedelta(days=slo["window_days"])
    total, errors, slow = _counts(session, x.id, start, slo["latency_ms"])
    ok = total - errors
    avail = 1 - errors / total if total else None
    fast = 1 - slow / ok if ok else None

    def budget(bad: int, n: int, target: float) -> dict:
        allowed = (1 - target) * n
        return {"allowed": round(allowed, 1), "used": bad,
                "remaining_pct": round(100 * (1 - bad / allowed), 1) if allowed > 0 else (100.0 if bad == 0 else 0.0)}

    burns = {}
    for label, minutes in (("5m", 5), ("30m", 30), ("1h", 60), ("6h", 360)):
        t, e, s_ = _counts(session, x.id, now - dt.timedelta(minutes=minutes), slo["latency_ms"])
        burns[label] = {"requests": t,
                        "availability": _burn(e, t, slo["availability_target"]),
                        "latency": _burn(s_, t - e, slo["latency_target"]) if t - e > 0 else None}

    def burning(kind: str) -> str | None:
        b = {k: (v[kind] or 0) for k, v in burns.items()}
        if b["1h"] > FAST and b["5m"] > FAST:
            return "fast"
        if b["6h"] > SLOW and b["30m"] > SLOW:
            return "slow"
        return None

    b_av = budget(errors, total, slo["availability_target"])
    b_lat = budget(slow, ok, slo["latency_target"])
    fast_burn = {k: burning(k) for k in ("availability", "latency")}
    if total == 0:
        state = "no traffic"
    elif min(b_av["remaining_pct"], b_lat["remaining_pct"]) <= 0:
        state = "breached"
    elif any(fast_burn.values()) or min(b_av["remaining_pct"], b_lat["remaining_pct"]) < 25:
        state = "at risk"
    else:
        state = "ok"
    return {"deployment_id": x.id, "name": x.name or f"{x.model_name}-{x.environment}", "model": x.model_name,
            "version": x.version, "environment": x.environment, "slo": slo, "window_requests": total,
            "sli": {"availability": round(avail, 5) if avail is not None else None,
                    "latency": round(fast, 5) if fast is not None else None},
            "latency_ms": _pcts(session, x.id, start),
            "budget": {"availability": b_av, "latency": b_lat},
            "burn": {k: {kk: (round(vv, 2) if isinstance(vv, float) else vv) for kk, vv in v.items()} for k, v in burns.items()},
            "burning": fast_burn, "status": state}


def capacity(session, x: Deployment, *, target_utilisation: float = 0.6, days: int = 14, now=None) -> dict:
    """How many Hub servers this endpoint needs at its peak, and when growth will need one more.

    Each server scores one request at a time per model (the preprocessing isn't re-entrant), so a server's
    capacity for a model is 1000 / (time per request in ms) requests a second. Peak load is the busiest minute
    in the period; the plan keeps utilisation under ``target_utilisation`` so queues stay short."""
    now = now or utcnow()
    since = now - dt.timedelta(days=days)
    rows = list(session.execute(select(RequestLog.ts, RequestLog.latency_ms, RequestLog.status)
                                .where(RequestLog.deployment_id == x.id, RequestLog.ts >= since)
                                .order_by(RequestLog.ts.desc()).limit(200_000)))
    servers_now = max(1, int(os.environ.get("AC_HUB_REPLICAS", "1") or 1))
    if not rows:
        return {"status": "no traffic", "servers_now": servers_now, "message": "No requests in the period yet."}
    ok = [r.latency_ms for r in rows if r.status < 500 and r.latency_ms is not None]
    service_ms = (sum(ok) / len(ok)) if ok else 0.0
    per_min = Counter(_aware(r.ts).strftime("%Y-%m-%d %H:%M") for r in rows)
    peak_rpm = max(per_min.values())
    peak_rps = peak_rpm / 60
    per_server_rps = 1000 / service_ms if service_ms > 0 else float("inf")
    utilisation = peak_rps / per_server_rps / servers_now if per_server_rps != float("inf") else 0.0
    needed = max(1, math.ceil(peak_rps / (per_server_rps * target_utilisation))) if per_server_rps != float("inf") else 1
    daily = Counter(_aware(r.ts).date().isoformat() for r in rows)
    days_sorted = sorted(daily)
    growth_per_day = None
    days_left = None
    if len(days_sorted) >= 5:
        import numpy as np
        xs = np.arange(len(days_sorted), dtype=float)
        ys = np.asarray([daily[d] for d in days_sorted], dtype=float)
        slope, intercept = np.polyfit(xs, ys, 1)
        growth_per_day = float(slope)
        mean_daily = float(ys.mean()) or 1.0
        if slope > 0 and utilisation > 0:
            # peak grows with daily volume; the day peak reaches target utilisation on the current servers
            factor_left = (target_utilisation * servers_now) / utilisation      # how many times today's peak still fits
            today = float(intercept + slope * xs[-1]) or mean_daily
            if factor_left > 1:
                days_left = max(0, int((today * factor_left - today) / slope))
            else:
                days_left = 0
    msg = (f"At the busiest minute ({peak_rpm} requests) each request took {service_ms:.0f} ms, so {servers_now} "
           f"server(s) ran at {utilisation:.0%} for this model. ")
    msg += (f"Keeping it under {target_utilisation:.0%} needs {needed} server(s)." if needed > servers_now else
            f"That is within the {target_utilisation:.0%} target.")
    if days_left is not None and needed <= servers_now:
        msg += f" At the current growth, another server will be needed in about {days_left} days."
    return {"status": "ok" if needed <= servers_now else "add capacity", "servers_now": servers_now,
            "servers_needed": needed, "peak_requests_per_minute": peak_rpm, "time_per_request_ms": round(service_ms, 1),
            "capacity_per_server_rps": round(per_server_rps, 1) if per_server_rps != float("inf") else None,
            "peak_utilisation": round(utilisation, 3), "target_utilisation": target_utilisation,
            "growth_requests_per_day": round(growth_per_day, 2) if growth_per_day is not None else None,
            "days_until_more_capacity": days_left, "message": msg}


def cost(session, x: Deployment, *, days: int = 30, now=None) -> dict:
    """Server cost per 1,000 requests: the Hub servers' cost for the period (``AC_HUB_SERVER_COST_PER_HOUR`` per
    server, in ``AC_HUB_CURRENCY``), shared between deployments by the time each spent scoring."""
    now = now or utcnow()
    since = now - dt.timedelta(days=days)
    rate = float(os.environ.get("AC_HUB_SERVER_COST_PER_HOUR", "0") or 0)
    currency = os.environ.get("AC_HUB_CURRENCY", "INR")
    servers = max(1, int(os.environ.get("AC_HUB_REPLICAS", "1") or 1))
    mine_n, mine_ms = session.execute(select(func.count(RequestLog.id), func.sum(RequestLog.latency_ms))
                                      .where(RequestLog.deployment_id == x.id, RequestLog.ts >= since)).one()
    ws_deps = [d.id for d in session.scalars(select(Deployment).where(Deployment.workspace_id == x.workspace_id))]
    all_ms = session.scalar(select(func.sum(RequestLog.latency_ms)).where(RequestLog.deployment_id.in_(ws_deps),
                                                                        RequestLog.ts >= since)) or 0.0
    mine_n, mine_ms = int(mine_n or 0), float(mine_ms or 0)
    if not rate:
        return {"configured": False, "requests": mine_n, "currency": currency,
                "message": "Set AC_HUB_SERVER_COST_PER_HOUR (and AC_HUB_CURRENCY) to see cost per 1,000 requests."}
    period_cost = rate * servers * days * 24
    share = mine_ms / all_ms if all_ms else 0.0
    mine_cost = period_cost * share
    per_1000 = mine_cost / mine_n * 1000 if mine_n else None
    return {"configured": True, "currency": currency, "requests": mine_n, "share_of_scoring_time": round(share, 4),
            "period_cost": round(mine_cost, 2), "cost_per_1000": round(per_1000, 4) if per_1000 is not None else None,
            "message": (f"{currency} {per_1000:,.2f} per 1,000 requests ({share:.0%} of the servers' scoring time over "
                        f"{days} days)") if per_1000 is not None else "No requests in the period."}


def latency_anomalies(session, x: Deployment, *, hours: int = 72, now=None) -> list[dict]:
    """Hours whose p95 latency was far from usual (robust z-score)."""
    from ..mci.doctor import anomalies
    now = now or utcnow()
    rows = list(session.execute(select(RequestLog.ts, RequestLog.latency_ms).where(
        RequestLog.deployment_id == x.id, RequestLog.ts >= now - dt.timedelta(hours=hours), RequestLog.status < 500)))
    by_hour: dict = {}
    for ts, ms in rows:
        by_hour.setdefault(_aware(ts).strftime("%Y-%m-%dT%H:00"), []).append(ms)
    hours_sorted = sorted(by_hour)
    p95 = []
    for h in hours_sorted:
        v = sorted(by_hour[h])
        p95.append(v[min(len(v) - 1, int(0.95 * (len(v) - 1)))])
    med = sorted(p95)[len(p95) // 2] if p95 else None
    return [{"hour": hours_sorted[i], "p95_ms": round(p95[i], 1), "usual_p95_ms": round(med, 1) if med else None,
             "requests": len(by_hour[hours_sorted[i]])} for i in anomalies(p95)]


def check_alerts(Session) -> int:
    """Scheduler hook: raise an alert for each deployment with an explicit SLO that is burning its budget fast
    or has breached it (at most one alert per deployment and kind an hour)."""
    raised = 0
    with Session() as s:
        now = utcnow()
        for x in s.scalars(select(Deployment).where(Deployment.status.in_(LIVE))):
            if not (x.config or {}).get("slo"):
                continue
            ev = evaluate(s, x, now=now)
            kinds = [(k, v) for k, v in ev["burning"].items() if v] + ([("budget", "breached")] if ev["status"] == "breached" else [])
            for what, how in kinds:
                entity = f"deployment:{x.id}"
                if how == "breached":
                    title = f"{ev['name']}: error budget used up (SLO breached)"
                else:
                    rate = ev["burn"]["1h" if how == "fast" else "6h"][what] or 0
                    title = f"{ev['name']}: {what} error budget burning {how} ({rate:.0f}x)"
                recent = s.scalar(select(Alert).where(Alert.entity == entity, Alert.title == title,
                                                      Alert.created_at >= now - dt.timedelta(hours=1)).limit(1))
                if recent is not None:
                    continue
                s.add(Alert(workspace_id=x.workspace_id, severity="critical" if how in ("fast", "breached") else "high",
                            category="model", title=title[:300], entity=entity,
                            details={"slo": ev["slo"], "budget": ev["budget"], "burn": ev["burn"]}))
                raised += 1
        s.commit()
    return raised
