"""Browser sessions and second-factor sign-in for the Hub.

Browser sessions: the Console exchanges a token for an ``HttpOnly`` + ``SameSite=Strict`` cookie
(``Secure`` over HTTPS), so page scripts never hold a credential. Writes made with the cookie also need the
``X-CSRF-Token`` header (the value of the readable ``mlpilot_csrf`` cookie) and, when the browser sends one, an
``Origin`` matching the Hub. Sessions end after ``AC_HUB_SESSION_IDLE_MINUTES`` (default 60) without use and
``AC_HUB_SESSION_HOURS`` (default 12) after sign-in, whichever comes first.

Second factor: ``AC_HUB_REQUIRE_MFA=1`` makes approvals, production promotions and deployments, and platform-admin
actions need a second factor: an OIDC sign-in whose ``amr`` claim shows one (``mfa``, ``otp``, ``hwk``...), a
browser session confirmed with a TOTP code, a token created from such a session, or an ``X-MFA-Code`` header
with a current code from the user's authenticator app (enrol at ``/api/me/mfa/setup``)."""

from __future__ import annotations

import base64
import datetime as _dt
import hashlib
import hmac
import os
import secrets
import struct
import time
from urllib.parse import quote, urlparse

from sqlalchemy import select

from .db import User, WebSession, utcnow
from .security import AuthError, hash_token, token_limits

COOKIE = "mlpilot_session"
CSRF_COOKIE = "mlpilot_csrf"
MFA_AMR = {"mfa", "otp", "hwk", "swk", "fido", "totp", "sc", "face", "fpt", "iris", "retina", "vbm"}
_SAFE = ("GET", "HEAD", "OPTIONS")


def _minutes(name: str, default: float) -> float:
    try:
        return float(os.environ.get(name, default))
    except ValueError:
        return default


def _aware(t):
    return t.replace(tzinfo=_dt.timezone.utc) if t is not None and t.tzinfo is None else t


# ── browser sessions ────────────────────────────────────────────────────────
def start(session, user: User, request, response) -> dict:
    """Sign a browser in as ``user``; sets the session and CSRF cookies on ``response``."""
    secret, csrf = secrets.token_urlsafe(32), secrets.token_urlsafe(24)
    limits = token_limits()
    hours = _minutes("AC_HUB_SESSION_HOURS", 12)
    now = utcnow()
    row = WebSession(secret_hash=hash_token(secret), csrf_hash=hash_token(csrf), user_id=user.id, created_at=now,
                     last_seen_at=now, expires_at=now + _dt.timedelta(hours=hours), scopes=limits.get("scopes"),
                     workspace=limits.get("workspace"), ip=request.client.host if request.client else None,
                     mfa_until=now + _dt.timedelta(minutes=_minutes("AC_HUB_MFA_MINUTES", 60)) if limits.get("mfa") else None)
    session.add(row)
    session.flush()
    secure = request.url.scheme == "https"
    age = int(hours * 3600)
    response.set_cookie(COOKIE, secret, max_age=age, httponly=True, secure=secure, samesite="strict", path="/")
    response.set_cookie(CSRF_COOKIE, csrf, max_age=age, httponly=False, secure=secure, samesite="strict", path="/")
    return {"session": row.id, "expires_at": row.expires_at.isoformat(), "idle_minutes": _minutes("AC_HUB_SESSION_IDLE_MINUTES", 60)}


def current(session, request) -> WebSession | None:
    """The browser session of this request (None if it has no session cookie); checks timeouts and CSRF."""
    secret = request.cookies.get(COOKIE)
    if not secret:
        return None
    row = session.scalar(select(WebSession).where(WebSession.secret_hash == hash_token(secret)))
    if row is None or row.revoked:
        raise AuthError(401, "Your session has ended; sign in again")
    now = utcnow()
    idle = _dt.timedelta(minutes=_minutes("AC_HUB_SESSION_IDLE_MINUTES", 60))
    if _aware(row.expires_at) < now or _aware(row.last_seen_at) + idle < now:
        row.revoked = True
        _commit_quietly(session)
        raise AuthError(401, "Your session timed out; sign in again")
    if request.method.upper() not in _SAFE:
        sent = request.headers.get("x-csrf-token", "")
        if not sent or not hmac.compare_digest(hash_token(sent), row.csrf_hash):
            raise AuthError(403, "Missing or wrong X-CSRF-Token header (send the mlpilot_csrf cookie's value)")
        origin = request.headers.get("origin")
        if origin and origin != "null" and urlparse(origin).netloc != request.url.netloc:
            raise AuthError(403, "Cross-site request refused")
    if (now - _aware(row.last_seen_at)).total_seconds() > 30:
        row.last_seen_at = now
    limits = token_limits()
    if limits is not None and isinstance(limits, dict):
        if row.scopes or row.workspace:
            limits.update(scopes=row.scopes, workspace=row.workspace)
        limits["mfa"] = bool(row.mfa_until and _aware(row.mfa_until) > now)
        limits["web_session"] = row.id
    return row


def _commit_quietly(session):
    try:
        session.commit()
    except Exception:  # noqa: BLE001
        session.rollback()


def end(session, request, response) -> None:
    secret = request.cookies.get(COOKIE)
    if secret:
        row = session.scalar(select(WebSession).where(WebSession.secret_hash == hash_token(secret)))
        if row is not None:
            row.revoked = True
    response.delete_cookie(COOKIE, path="/")
    response.delete_cookie(CSRF_COOKIE, path="/")


# ── TOTP (RFC 6238) ─────────────────────────────────────────────────────────
STEP = 30


def new_totp_secret() -> str:
    return base64.b32encode(secrets.token_bytes(20)).decode().rstrip("=")


def totp(secret: str, step: int) -> str:
    key = base64.b32decode(secret + "=" * (-len(secret) % 8), casefold=True)
    digest = hmac.new(key, struct.pack(">Q", step), hashlib.sha1).digest()
    off = digest[-1] & 0x0F
    return f"{(struct.unpack('>I', digest[off:off + 4])[0] & 0x7FFFFFFF) % 1_000_000:06d}"


def check_totp(secret: str, code: str, *, last_step: int | None = None, now: float | None = None) -> int | None:
    """The time step ``code`` matches (one step of clock drift either way), or None. A step at or before
    ``last_step`` is refused, so a code can't be used twice."""
    code = "".join(ch for ch in str(code or "") if ch.isdigit())
    if len(code) != 6:
        return None
    t = int((time.time() if now is None else now) // STEP)
    for step in (t, t - 1, t + 1):
        if (last_step is None or step > last_step) and hmac.compare_digest(totp(secret, step), code):
            return step
    return None


def otpauth_uri(secret: str, account: str, issuer: str = "MLPilot Hub") -> str:
    return (f"otpauth://totp/{quote(issuer)}:{quote(account)}?secret={secret}&issuer={quote(issuer)}"
            f"&algorithm=SHA1&digits=6&period={STEP}")


def seal_secret(secret: str) -> str:
    from .storage import Encryptor
    enc = Encryptor.from_env()
    return "enc:" + base64.b64encode(enc.seal(secret.encode())).decode() if enc else secret


def open_secret(stored: str) -> str:
    if not stored.startswith("enc:"):
        return stored
    from .storage import Encryptor
    enc = Encryptor.from_env()
    if enc is None:
        raise AuthError(500, "The second-factor secrets are encrypted: set AC_HUB_ENCRYPTION_KEY")
    return enc.open(base64.b64decode(stored[4:])).decode()


def verify_user_code(session, user: User, code: str) -> bool:
    if not (user.totp_enabled and user.totp_secret):
        return False
    step = check_totp(open_secret(user.totp_secret), code, last_step=user.totp_last_step)
    if step is None:
        return False
    user.totp_last_step = step
    return True


# ── requiring a second factor ───────────────────────────────────────────────
def mfa_required() -> bool:
    return os.environ.get("AC_HUB_REQUIRE_MFA", "0").strip().lower() in ("1", "true", "yes", "on")


def note_header_code(session, request, user: User) -> None:
    """An ``X-MFA-Code`` header with a current code counts as a second factor for this request."""
    code = request.headers.get("x-mfa-code")
    limits = token_limits()
    if code and isinstance(limits, dict) and not limits.get("mfa"):
        if not verify_user_code(session, user, code):
            raise AuthError(401, "The X-MFA-Code is wrong, expired or already used")
        limits["mfa"] = True


def require_mfa(user: User, action: str) -> None:
    """Refuse ``action`` unless this request carries a second factor (when ``AC_HUB_REQUIRE_MFA`` is on)."""
    if not mfa_required():
        return
    if not token_limits().get("mfa"):
        how = ("confirm your sign-in with your authenticator code (Console: Confirm with code; API: an "
               "X-MFA-Code header)" if user.totp_enabled else
               "set up an authenticator app first (POST /api/me/mfa/setup), or sign in with SSO using a second factor")
        raise AuthError(403, f"{action} needs a second factor: {how}")
