"""Licences and usage metering for paid MLPilot plans.

MLPilot is open source (MIT): without a licence the Hub runs as **Community**, with every feature and no
limits. A licence, issued and signed by DataSpoof, records the customer's plan: named users, live models,
support level and expiry. The Hub shows it to admins, meters usage against it every day, and writes a
monthly usage report for renewals.

By default limits are **soft**: going over shows a warning to admins and writes ``license.limit_exceeded``
to the audit log once a day, and nothing stops working. ``AC_HUB_LICENSE_ENFORCE=1`` makes them hard: new
users and new live models beyond the plan are refused. After expiry there are 30 days' grace, then the Hub
reports the plan as expired (still running, as Community).

Licence text (``mlpilot license issue`` prints one)::

    -----BEGIN MLPILOT LICENSE-----
    <base64 JSON payload>.<base64 Ed25519 signature>
    -----END MLPILOT LICENSE-----

Install it with ``AC_HUB_LICENSE`` (the text, a file path or a secret reference) or in Settings, which
stores it in the database.
"""

from __future__ import annotations

import base64
import datetime as _dt
import hashlib
import json
import os
import uuid
from pathlib import Path

from sqlalchemy import func, select

#: DataSpoof's licence-signing public keys (Ed25519, raw, base64). The newest first; old ones stay so licences
#: issued before a key rotation keep working.
PUBLIC_KEYS = ("hM1OKziy0ZpQUUwyeJcrzC50pZJ9+vW3YOKOHxlr7vI=",)

BEGIN, END = "-----BEGIN MLPILOT LICENSE-----", "-----END MLPILOT LICENSE-----"
PLANS = ("community", "pilot", "starter", "business", "enterprise")
GRACE_DAYS = 30
SETTING = "license"
PLATFORM = "_platform"                      # Usage.org_id for platform-wide metering


class LicenseError(ValueError):
    pass


def _b64(b: bytes) -> str:
    return base64.urlsafe_b64encode(b).decode().rstrip("=")


def _unb64(s: str) -> bytes:
    return base64.urlsafe_b64decode(s + "=" * (-len(s) % 4))


# ── issuing (DataSpoof only: needs the private key) ─────────────────────────
def keygen(path) -> str:
    """Write a new private signing key (PEM) to ``path``; returns its public key for ``PUBLIC_KEYS``."""
    from cryptography.hazmat.primitives import serialization
    from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
    k = Ed25519PrivateKey.generate()
    p = Path(path)
    if p.exists():
        raise LicenseError(f"{p} already exists: refusing to overwrite a signing key")
    p.write_bytes(k.private_bytes(serialization.Encoding.PEM, serialization.PrivateFormat.PKCS8, serialization.NoEncryption()))
    try:
        os.chmod(p, 0o600)
    except OSError:
        pass
    return base64.b64encode(k.public_key().public_bytes(serialization.Encoding.Raw, serialization.PublicFormat.Raw)).decode()


def issue(private_key_pem: bytes, *, customer: str, plan: str, users: int | None, models: int | None,
          days: int = 365, features: list[str] | None = None, support: str | None = None,
          start: _dt.date | None = None, notes: str | None = None) -> str:
    """Sign a licence. ``users`` / ``models`` None means unlimited."""
    from cryptography.hazmat.primitives import serialization
    if plan not in PLANS[1:]:
        raise LicenseError(f"plan must be one of {', '.join(PLANS[1:])}")
    if not customer.strip():
        raise LicenseError("customer is required")
    start = start or _dt.date.today()
    payload = {"id": uuid.uuid4().hex[:12], "customer": customer.strip(), "plan": plan, "users": users, "models": models,
               "features": sorted(set(features or [])), "support": support or plan,
               "issued": start.isoformat(), "expires": (start + _dt.timedelta(days=days)).isoformat()}
    if notes:
        payload["notes"] = notes
    body = json.dumps(payload, separators=(",", ":"), sort_keys=True).encode()
    key = serialization.load_pem_private_key(private_key_pem, password=None)
    sig = key.sign(body)
    return f"{BEGIN}\n{_b64(body)}.{_b64(sig)}\n{END}\n"


# ── verifying (every Hub) ───────────────────────────────────────────────────
def verify(text: str, keys: tuple[str, ...] | None = None) -> dict:
    """The payload of a genuine licence; ``LicenseError`` for anything altered, malformed or unsigned."""
    from cryptography.exceptions import InvalidSignature
    from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PublicKey
    raw = (text or "").strip()
    if BEGIN in raw:
        raw = raw.split(BEGIN, 1)[1].split(END, 1)[0]
    raw = "".join(raw.split())
    try:
        body_b64, sig_b64 = raw.split(".")
        body, sig = _unb64(body_b64), _unb64(sig_b64)
    except ValueError:
        raise LicenseError("This isn't an MLPilot licence (expected the BEGIN/END block from DataSpoof)") from None
    for k in keys or PUBLIC_KEYS:
        try:
            Ed25519PublicKey.from_public_bytes(base64.b64decode(k)).verify(sig, body)
            break
        except InvalidSignature:
            continue
    else:
        raise LicenseError("The licence signature doesn't match: it was changed, or not issued by DataSpoof")
    try:
        payload = json.loads(body)
        _dt.date.fromisoformat(payload["expires"])
    except (ValueError, KeyError):
        raise LicenseError("The licence is signed but its contents are malformed") from None
    return payload


def state(payload: dict | None, today: _dt.date | None = None) -> dict:
    """Plan, limits and status (``community``, ``active``, ``grace``, ``expired``) for a verified payload."""
    today = today or _dt.datetime.now(_dt.timezone.utc).date()
    if not payload:
        return {"plan": "community", "status": "community", "customer": None, "users": None, "models": None,
                "features": [], "support": "community", "expires": None, "days_left": None, "id": None}
    exp = _dt.date.fromisoformat(payload["expires"])
    left = (exp - today).days
    status = "active" if left >= 0 else ("grace" if left >= -GRACE_DAYS else "expired")
    out = {k: payload.get(k) for k in ("id", "customer", "plan", "users", "models", "features", "support", "issued", "expires")}
    out.update(status=status, days_left=left)
    if status == "expired":                         # past grace: limits no longer apply, support has lapsed
        out.update(users=None, models=None)
    return out


def load_text(Session) -> tuple[str | None, str]:
    """The installed licence text and where it came from (``environment`` | ``database`` | ``none``)."""
    from ..secretstore import resolve
    from .db import HubSetting
    env = os.environ.get("AC_HUB_LICENSE")
    if env:
        val = resolve(env) or ""
        if BEGIN not in val and len(val) < 1024 and Path(val).is_file():
            val = Path(val).read_text(encoding="utf-8")
        return val, "environment"
    with Session() as s:
        row = s.get(HubSetting, SETTING)
        return (row.value, "database") if row else (None, "none")


def current(Session) -> dict:
    text, source = load_text(Session)
    if not text:
        return {**state(None), "source": source, "error": None}
    try:
        return {**state(verify(text)), "source": source, "error": None}
    except LicenseError as exc:
        return {**state(None), "source": source, "error": str(exc)}


# ── metering ────────────────────────────────────────────────────────────────
def usage_now(session) -> dict:
    """Named users (active people, invited or signed in; not service accounts), live models (deployments serving traffic), and
    predictions served this calendar month."""
    from .db import Deployment, RequestLog, User
    users = session.scalar(select(func.count()).select_from(User).where(       # invited people count too
        User.is_service.is_(False), (User.active.is_(None)) | (User.active.is_(True)))) or 0
    live = session.scalar(select(func.count(func.distinct(func.coalesce(Deployment.name, Deployment.model_name)))).where(
        Deployment.status.in_(("active", "canary", "shadow")))) or 0
    now = _dt.datetime.now(_dt.timezone.utc)
    month_start = now.replace(day=1, hour=0, minute=0, second=0, microsecond=0)
    preds = session.scalar(select(func.count()).select_from(RequestLog).where(RequestLog.ts >= month_start)) or 0
    return {"users": int(users), "models": int(live), "predictions_this_month": int(preds)}


def over_limits(lic: dict, usage: dict) -> list[dict]:
    out = []
    for key, label in (("users", "named users"), ("models", "live models")):
        limit = lic.get(key)
        if limit is not None and usage[key] > limit:
            out.append({"metric": key, "label": label, "used": usage[key], "limit": limit})
    return out


def snapshot(Session) -> dict:
    """Record today's usage (once a day; later calls today overwrite it) and audit any overage once a day."""
    from .db import Usage
    from .security import audit
    day = _dt.datetime.now(_dt.timezone.utc).date().isoformat()
    lic = current(Session)
    with Session() as s:
        usage = usage_now(s)
        for kind in ("users", "models", "predictions_this_month"):
            row = s.scalar(select(Usage).where(Usage.org_id == PLATFORM, Usage.day == day, Usage.kind == kind))
            if row is None:
                s.add(Usage(org_id=PLATFORM, day=day, kind=kind, amount=float(usage[kind])))
            else:
                row.amount = float(usage[kind])
        for o in over_limits(lic, usage):
            marker = s.scalar(select(Usage).where(Usage.org_id == PLATFORM, Usage.day == day, Usage.kind == f"over:{o['metric']}"))
            if marker is None:
                s.add(Usage(org_id=PLATFORM, day=day, kind=f"over:{o['metric']}", amount=float(o["used"])))
                audit(s, "licensing", "license.limit_exceeded", details={**o, "plan": lic["plan"], "license": lic["id"]})
        s.commit()
    return usage


def enforce(session, metric: str) -> None:
    """With ``AC_HUB_LICENSE_ENFORCE=1``, refuse adding one more of ``metric`` (users | models) beyond the plan."""
    if os.environ.get("AC_HUB_LICENSE_ENFORCE", "0") not in ("1", "true", "yes"):
        return
    from .security import AuthError
    lic = current(_session_factory(session))
    limit = lic.get(metric)
    if limit is None:
        return
    used = usage_now(session)[metric]
    if used >= limit:
        label = {"users": "named users", "models": "live models"}[metric]
        raise AuthError(403, f"Your {lic['plan']} licence covers {limit} {label} and {used} are in use. Retire one, or "
                             "contact support@dataspoof.in to extend the licence.")


def _session_factory(session):
    from sqlalchemy.orm import sessionmaker
    return sessionmaker(session.get_bind(), expire_on_commit=False)


def usage_report(Session, month: str | None = None) -> dict:
    """Daily usage for ``month`` (``YYYY-MM``, default this month) with the licence it was measured against,
    the peaks, and a SHA-256 over the contents so edits are visible."""
    from .db import Usage
    month = month or _dt.datetime.now(_dt.timezone.utc).strftime("%Y-%m")
    try:
        _dt.date.fromisoformat(month + "-01")
    except ValueError:
        raise LicenseError("month must look like 2026-12") from None
    lic = current(Session)
    with Session() as s:
        rows = s.scalars(select(Usage).where(Usage.org_id == PLATFORM, Usage.day.like(f"{month}-%"),
                                             Usage.kind.in_(("users", "models", "predictions_this_month"))).order_by(Usage.day)).all()
    days: dict[str, dict] = {}
    for r in rows:
        days.setdefault(r.day, {"day": r.day})[r.kind] = int(r.amount)
    daily = list(days.values())
    peaks = {k: max((d.get(k, 0) for d in daily), default=0) for k in ("users", "models", "predictions_this_month")}
    report = {"month": month, "license": {k: lic.get(k) for k in ("id", "customer", "plan", "users", "models", "expires", "status")},
              "peaks": peaks, "over": over_limits(lic, peaks), "daily": daily,
              "generated_at": _dt.datetime.now(_dt.timezone.utc).isoformat(timespec="seconds")}
    report["sha256"] = hashlib.sha256(json.dumps({k: v for k, v in report.items() if k != "generated_at"},
                                                 sort_keys=True).encode()).hexdigest()
    return report


__all__ = ["PUBLIC_KEYS", "PLANS", "LicenseError", "keygen", "issue", "verify", "state", "current", "usage_now",
           "over_limits", "snapshot", "enforce", "usage_report"]
