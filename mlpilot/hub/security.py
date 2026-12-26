"""Hub authentication (OIDC bearer tokens + API tokens), RBAC and the hash-chained audit log."""

from __future__ import annotations

import contextvars
import datetime as _dt
import hashlib
import hmac
import json
import os
import secrets

from sqlalchemy import select

from .db import ROLES, ApiToken, AuditEntry, DeploymentKey, Membership, User, Workspace, utcnow

TOKEN_PREFIX = "ach_"
KEY_PREFIX = "mlp_"                       # deployment keys: one prediction endpoint, nothing else
SCOPES = ("read", "write", "predict", "scim")   # "scim": only the directory-sync API (/scim/v2/...)
DEFAULT_TOKEN_DAYS = 30
MAX_TOKEN_DAYS = 365

# Per request, the limits of the token that authenticated it ({"scopes": [...], "workspace": ...}). The request
# middleware sets a fresh dict; sign-in fills it in (the dict is shared, so it reaches the endpoint even though
# FastAPI runs dependencies in a worker thread with a copy of the context).
TOKEN_LIMITS: contextvars.ContextVar = contextvars.ContextVar("hub_token_limits", default=None)


class AuthError(Exception):
    def __init__(self, status: int, message: str):
        super().__init__(message)
        self.status, self.message = status, message


# ── API tokens ──────────────────────────────────────────────────────────────

def hash_token(token: str) -> str:
    return hashlib.sha256(token.encode()).hexdigest()


def create_token(session, user: User, name: str, days: int | None = DEFAULT_TOKEN_DAYS, *, scopes=None,
                 workspace: str | None = None, mfa: bool | None = None) -> str:
    """Create an API token; returns the token (shown once — only its hash is stored).

    ``scopes``: None (everything the owner can do) or a subset of ``read`` (GET only), ``write`` and ``predict``
    (prediction endpoints only). ``workspace``: confine the token to one workspace. A token always expires:
    ``days`` is capped at ``MAX_TOKEN_DAYS``."""
    if scopes is not None:
        scopes = sorted(set(scopes))
        bad = [s for s in scopes if s not in SCOPES]
        if bad or not scopes:
            raise AuthError(422, f"scopes must be a non-empty subset of {list(SCOPES)}")
    days = min(int(days or MAX_TOKEN_DAYS), MAX_TOKEN_DAYS)
    token = TOKEN_PREFIX + secrets.token_urlsafe(32)
    session.add(ApiToken(user_id=user.id, name=name, prefix=token[:12], token_hash=hash_token(token),
                         expires_at=utcnow() + _dt.timedelta(days=days), scopes=scopes, workspace=workspace, mfa=mfa))
    return token


def token_limits() -> dict:
    """The current request's token limits ({} when unrestricted or outside a request)."""
    limits = TOKEN_LIMITS.get()
    return limits if limits is not None else {}        # the request's own dict, even while it's still empty


def create_deployment_key(session, workspace: Workspace, deployment: str, name: str, *, days: int = 90,
                          allowed_ips=None, daily_quota: int | None = None, created_by: str | None = None):
    """A key that can only call ``POST /v1/predict/<deployment>`` in ``workspace``; returns (row, key)."""
    import ipaddress
    nets = []
    for cidr in allowed_ips or []:
        try:
            nets.append(str(ipaddress.ip_network(str(cidr).strip(), strict=False)))
        except ValueError:
            raise AuthError(422, f"allowed_ips: {cidr!r} is not an IP address or CIDR range") from None
    key = KEY_PREFIX + secrets.token_urlsafe(32)
    row = DeploymentKey(workspace_id=workspace.id, deployment=deployment, name=name, prefix=key[:12],
                        key_hash=hash_token(key), created_by=created_by, allowed_ips=nets or None,
                        daily_quota=daily_quota, expires_at=utcnow() + _dt.timedelta(days=min(days, MAX_TOKEN_DAYS)))
    session.add(row)
    session.flush()
    return row, key


def deployment_key(session, key: str, *, deployment: str, client_ip: str | None, records: int = 0) -> DeploymentKey:
    """Check a deployment key for one call to ``deployment`` from ``client_ip`` scoring ``records`` records."""
    import ipaddress
    row = session.scalar(select(DeploymentKey).where(DeploymentKey.key_hash == hash_token(key)))
    if row is None or row.revoked:
        raise AuthError(401, "Invalid or revoked deployment key")
    expires = row.expires_at
    if expires is not None and expires.tzinfo is None:
        expires = expires.replace(tzinfo=_dt.timezone.utc)
    if expires is not None and expires < utcnow():
        raise AuthError(401, "Deployment key expired")
    if row.deployment != deployment:
        raise AuthError(403, "This key belongs to another deployment")
    if row.allowed_ips:
        try:
            addr = ipaddress.ip_address(client_ip or "")
        except ValueError:
            addr = None
        if addr is None or not any(addr in ipaddress.ip_network(n) for n in row.allowed_ips):
            raise AuthError(403, "This key can't be used from this address")
    today = utcnow().strftime("%Y-%m-%d")
    if row.used_day != today:
        row.used_day, row.used_today = today, 0
    if row.daily_quota is not None and records and row.used_today + records > row.daily_quota:
        raise AuthError(429, f"This key's daily quota of {row.daily_quota} records is used up")
    row.used_today = (row.used_today or 0) + records
    row.last_used_at = utcnow()
    return row


def user_from_api_token(session, token: str) -> User:
    row = session.scalar(select(ApiToken).where(ApiToken.token_hash == hash_token(token)))
    if row is None or row.revoked:
        raise AuthError(401, "Invalid or revoked token")
    expires = row.expires_at
    if expires is not None and expires.tzinfo is None:
        expires = expires.replace(tzinfo=_dt.timezone.utc)
    if expires is not None and expires < utcnow():
        raise AuthError(401, "Token expired")
    limits = TOKEN_LIMITS.get()
    if limits is not None and (row.scopes or row.workspace):
        limits.update(scopes=list(row.scopes) if row.scopes else None, workspace=row.workspace, token_id=row.id)
    if limits is not None:
        limits["mfa"] = bool(row.mfa)
    # refreshed at most once a minute: writing it on every request turns each page load (half a dozen parallel
    # reads) into a queue of writes, which on SQLite fails with "database is locked" behind any long writer
    now = utcnow()
    last = row.last_used_at
    if last is not None and last.tzinfo is None:
        last = last.replace(tzinfo=_dt.timezone.utc)
    if last is None or now - last > _dt.timedelta(seconds=60):
        row.last_used_at = now
    return row.user


# paths a scoped token may never use: managing tokens, accounts, organisations and the audit log
_UNSCOPED_ONLY = ("/api/tokens", "/api/orgs", "/api/users", "/api/admin", "/api/audit", "/api/service-accounts")


def enforce_token_limits(request, limits: dict):
    """Refuse what a scoped or workspace-confined token may not do on this request."""
    if not limits.get("scopes") and not limits.get("workspace"):
        return
    scopes = set(limits.get("scopes") or SCOPES)
    path, method = request.url.path, request.method.upper()
    if path.startswith("/scim/"):
        if "scim" not in scopes:
            raise AuthError(403, "The directory-sync API needs a token with the 'scim' scope")
        return
    if scopes == {"scim"}:
        raise AuthError(403, "This token can only call the directory-sync API (/scim/v2/...)")
    reading = method in ("GET", "HEAD", "OPTIONS")
    if path.startswith("/v1/predict/"):
        if not reading and not scopes & {"predict", "write"}:
            raise AuthError(403, "This token can't call prediction endpoints (it lacks the 'predict' scope)")
        return
    if scopes == {"predict"}:
        raise AuthError(403, "This token can only call prediction endpoints (/v1/predict/...)")
    if path.startswith(_UNSCOPED_ONLY) or (path.rstrip("/") == "/api/workspaces" and not reading):
        raise AuthError(403, "A scoped token can't manage tokens, accounts, organisations, workspaces or the audit log")
    if not reading and "write" not in scopes:
        raise AuthError(403, "This token is read-only (it lacks the 'write' scope)")
    confined = limits.get("workspace")
    if confined and path.startswith("/api/workspaces/"):
        name = path.split("/")[3]
        if name and name != confined:
            raise AuthError(404, "Workspace not found")


def enforce_scope_for_predict(request):
    enforce_token_limits(request, token_limits())


# ── OIDC (Okta, Azure AD / Entra ID, Google, Keycloak, Auth0 …) ─────────────

class OIDCVerifier:
    """Validates OIDC access/ID tokens (JWT) against the issuer's published keys (JWKS).

    Configure with ``AC_OIDC_ISSUER`` and ``AC_OIDC_AUDIENCE`` (and optionally ``AC_OIDC_JWKS_URL``;
    by default it is discovered from ``<issuer>/.well-known/openid-configuration``)."""

    def __init__(self, issuer: str, audience: str, jwks_url: str | None = None, *, leeway: int = 30):
        import jwt
        self.issuer, self.audience, self.leeway = issuer.rstrip("/"), audience, leeway
        if jwks_url is None:
            import urllib.request
            with urllib.request.urlopen(f"{self.issuer}/.well-known/openid-configuration", timeout=10) as r:  # noqa: S310
                jwks_url = json.loads(r.read())["jwks_uri"]
        self._jwks = jwt.PyJWKClient(jwks_url, cache_keys=True, lifespan=3600)

    def claims(self, token: str) -> dict:
        import jwt
        try:
            key = self._jwks.get_signing_key_from_jwt(token).key
            return jwt.decode(token, key, algorithms=["RS256", "RS384", "RS512", "ES256", "ES384", "PS256"],
                              audience=self.audience, issuer=self.issuer, leeway=self.leeway,
                              options={"require": ["exp", "iat", "sub"]})
        except jwt.PyJWTError as exc:
            raise AuthError(401, f"Invalid identity token: {exc}") from None

    @classmethod
    def from_env(cls):
        from ..secretstore import resolve
        issuer = resolve(os.environ.get("AC_OIDC_ISSUER"))
        if not issuer:
            return None
        return cls(issuer, resolve(os.environ.get("AC_OIDC_AUDIENCE", "mlpilot-hub")),
                   resolve(os.environ.get("AC_OIDC_JWKS_URL")))


def user_from_claims(session, claims: dict, *, group_roles: dict | None = None, group_claim: str = "groups") -> User:
    """Find or create (just-in-time provisioning) the user for verified OIDC claims.

    ``group_roles`` maps identity-provider groups to workspace roles, e.g.
    ``{"ml-admins": ("*", "admin"), "churn-team": ("churn", "data_scientist")}`` — memberships
    are synced on every login, so access follows the identity provider."""
    subject = f"oidc:{claims['sub']}"
    user = session.scalar(select(User).where(User.subject == subject))
    if user is None and claims.get("email"):
        # someone added before their first sign-in (by email, or pushed by SCIM): link that account
        user = session.scalar(select(User).where(User.email == claims["email"],
                                                 User.subject.like("pending:%") | User.subject.like("scim:%")))
        if user is not None:
            user.subject = subject
    if user is None:
        user = User(subject=subject, email=claims.get("email"), name=claims.get("name") or claims.get("email"))
        session.add(user)
        session.flush()
    else:
        user.email = claims.get("email") or user.email
        user.name = claims.get("name") or user.name
    from .db import GroupMapping
    from .permissions import rank
    stored = {}
    for gm in session.scalars(select(GroupMapping)):
        stored.setdefault(gm.group_name, []).append((gm.workspace, gm.role))
    pairs = []
    for group in claims.get(group_claim, []) or []:
        if (group_roles or {}).get(group):
            pairs.append(tuple(group_roles[group]))
        pairs.extend(stored.get(group, []))
    for ws_name, role in pairs:
        if ws_name == "*" and role == "admin":
            user.is_admin = True
            continue
        ws = session.scalar(select(Workspace).where(Workspace.name == ws_name))
        if ws is None:
            continue
        m = session.scalar(select(Membership).where(Membership.user_id == user.id, Membership.workspace_id == ws.id))
        if m is None:
            session.add(Membership(user_id=user.id, workspace_id=ws.id, role=role, source="oidc"))
        elif rank(session, role) > rank(session, m.role):
            m.role = role
    return user


# ── RBAC ────────────────────────────────────────────────────────────────────

def role_in(session, user: User, workspace: Workspace) -> str | None:
    confined = token_limits().get("workspace")
    if confined and workspace.name != confined:
        return None                                   # a workspace-scoped token sees no other workspace
    if user.is_admin:
        return "admin"
    m = session.scalar(select(Membership).where(Membership.user_id == user.id,
                                                Membership.workspace_id == workspace.id))
    if m is None:
        return None
    from .permissions import base_of
    return base_of(session, m.role)            # a custom role ranks as its base role


def require_role(session, user: User, workspace: Workspace, minimum: str) -> str:
    role = role_in(session, user, workspace)
    if role is None:
        raise AuthError(404, "Workspace not found")              # don't reveal workspaces you can't see
    if ROLES[role] < ROLES[minimum]:
        raise AuthError(403, f"This needs the '{minimum}' role in workspace '{workspace.name}' (you are '{role}')")
    return role


# ── audit log (tamper-evident: every entry hashes the previous one) ─────────

GENESIS = "0" * 64


def _entry_hash(prev: str, ts: str, actor: str, action: str, workspace, target, details: dict) -> str:
    body = json.dumps({"prev": prev, "ts": ts, "actor": actor, "action": action, "workspace": workspace,
                       "target": target, "details": details}, sort_keys=True, default=str, separators=(",", ":"))
    return hashlib.sha256(body.encode()).hexdigest()


def audit(session, actor: str, action: str, *, workspace: str | None = None, target: str | None = None,
          details: dict | None = None, ip: str | None = None) -> AuditEntry:
    dialect = session.get_bind().dialect.name
    if dialect == "postgresql":
        # serialise appends across server processes so the chain can't fork (released at commit)
        from sqlalchemy import text
        session.execute(text("SELECT pg_advisory_xact_lock(7426001)"))
    elif dialect == "sqlite":
        # take SQLite's write lock before reading the chain's head (held to commit): reads alone run outside a
        # transaction, so two concurrent requests could both link to the same entry and fork the chain
        from sqlalchemy import text
        session.execute(text("UPDATE audit_log SET id = id WHERE id = -1"))
    last = session.scalar(select(AuditEntry).order_by(AuditEntry.id.desc()).limit(1))
    prev = last.hash if last else GENESIS
    ts = utcnow().replace(microsecond=0)
    details = json.loads(json.dumps(details or {}, default=str))
    entry = AuditEntry(ts=ts, actor=actor, action=action, workspace=workspace, target=target, details=details, ip=ip,
                       prev_hash=prev, hash=_entry_hash(prev, ts.isoformat(), actor, action, workspace, target, details))
    session.add(entry)
    session.flush()
    from .audit_sink import entry_dict
    session.info.setdefault("audit_out", []).append(entry_dict(entry))     # streamed out once committed
    return entry


def verify_audit_chain(session) -> dict:
    """Recompute every hash. Any edited, deleted or reordered entry breaks the chain."""
    prev, count = GENESIS, 0
    for e in session.scalars(select(AuditEntry).order_by(AuditEntry.id)):
        ts = e.ts if e.ts.tzinfo else e.ts.replace(tzinfo=_dt.timezone.utc)
        expected = _entry_hash(prev, ts.isoformat(), e.actor, e.action, e.workspace, e.target, e.details)
        if e.prev_hash != prev or not hmac.compare_digest(e.hash, expected):
            return {"valid": False, "entries": count, "broken_at": e.id}
        prev, count = e.hash, count + 1
    return {"valid": True, "entries": count, "head": prev}
