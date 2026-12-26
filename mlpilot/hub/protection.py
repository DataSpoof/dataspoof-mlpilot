"""Transport and abuse protection for the Hub: HTTPS enforcement (with HSTS), rate limits per caller, and a
lockout for callers that keep presenting bad credentials.

Settings (environment variables; each may be a secret reference):

* ``AC_HUB_REQUIRE_HTTPS``  ``auto`` (default): plain HTTP is refused from anything but this machine; ``1``: refused
  from everywhere; ``0``: allowed (only behind a network you control). Behind a TLS proxy, run uvicorn with
  ``--proxy-headers --forwarded-allow-ips <proxy>`` so the proxy's ``X-Forwarded-Proto`` is believed.
* ``AC_HUB_HSTS_SECONDS``   HSTS max-age sent on HTTPS responses (default one year; ``0`` turns it off).
* ``AC_HUB_RATE_LIMIT``     API requests per caller (default ``600/minute``; a caller is its token, else its IP).
* ``AC_HUB_PREDICT_RATE_LIMIT``  prediction requests per caller (default ``1200/minute``).
* ``AC_HUB_LOCKOUT``        ``failures/window_seconds/lock_seconds`` (default ``10/300/900``): after 10 rejected
  credentials from one address within 5 minutes, that address is refused for 15 minutes.
* ``AC_HUB_REPLICAS``       how many Hub servers share the load (default 1): each enforces its share of the rate
  limits, and the lockout is kept in the database so every server sees every failure (see ``cluster.py``).
"""

from __future__ import annotations

import hashlib
import ipaddress
import os
import threading
import time
from collections import OrderedDict, deque

from starlette.responses import JSONResponse

LOCAL_HOSTS = {"127.0.0.1", "::1", "localhost", "testclient"}       # "testclient": Starlette's in-process test client


def _env(name: str, default: str) -> str:
    from ..secretstore import resolve
    return (resolve(os.environ.get(name)) or default).strip()


def is_local(host: str | None) -> bool:
    if not host:
        return False
    if host in LOCAL_HOSTS:
        return True
    try:
        return ipaddress.ip_address(host).is_loopback
    except ValueError:
        return False


class Lockout:
    """Counts rejected credentials per address; refuses the address for a while after too many."""

    def __init__(self, spec: str = "10/300/900", max_clients: int = 50_000):
        try:
            n, window, lock = (float(x) for x in spec.split("/"))
        except ValueError:
            raise ValueError(f"AC_HUB_LOCKOUT must look like '10/300/900', got {spec!r}") from None
        self.limit, self.window, self.lock_for = int(n), window, lock
        self.failures: OrderedDict = OrderedDict()
        self.locked: dict = {}
        self.max_clients = max_clients
        self.mutex = threading.Lock()

    def locked_for(self, client: str, now: float | None = None) -> float:
        now = time.monotonic() if now is None else now
        with self.mutex:
            until = self.locked.get(client)
            if until is None:
                return 0.0
            if until <= now:
                self.locked.pop(client, None)
                return 0.0
            return until - now

    def fail(self, client: str, now: float | None = None) -> bool:
        """Record a rejected credential; True when this locks the client."""
        now = time.monotonic() if now is None else now
        with self.mutex:
            q = self.failures.pop(client, None) or deque()
            q.append(now)
            while q and q[0] < now - self.window:
                q.popleft()
            self.failures[client] = q
            while len(self.failures) > self.max_clients:
                self.failures.popitem(last=False)
            if len(q) >= self.limit:
                self.locked[client] = now + self.lock_for
                self.failures.pop(client, None)
                return True
            return False

    def succeed(self, client: str):
        with self.mutex:
            self.failures.pop(client, None)


def caller_key(request) -> str:
    """The token's fingerprint when one is sent (so a NAT'd office isn't one bucket), else the address."""
    header = request.headers.get("authorization", "")
    cred = header[7:].strip() if header.lower().startswith("bearer ") else request.headers.get("x-api-key", "").strip()
    if not cred:
        cred = request.cookies.get("mlpilot_session", "")
    if cred:
        return "cred:" + hashlib.sha256(cred.encode()).hexdigest()[:20]
    return "ip:" + (request.client.host if request.client else "unknown")


def install(app, *, on_lockout=None, Session=None):
    """Add the protections to ``app`` (call before other middleware so they run first). With ``Session`` and
    more than one replica (``AC_HUB_REPLICAS``), the lockout is shared through the database."""
    from ..deploy.server import RateLimiter
    from .cluster import SharedLockout, per_server, replicas
    mode = _env("AC_HUB_REQUIRE_HTTPS", "auto").lower()
    if mode not in ("auto", "1", "0", "true", "false", "yes", "no"):
        raise ValueError("AC_HUB_REQUIRE_HTTPS must be auto, 1 or 0")
    hsts = int(_env("AC_HUB_HSTS_SECONDS", "31536000"))
    api_limit = RateLimiter(per_server(_env("AC_HUB_RATE_LIMIT", "600/minute")))
    predict_limit = RateLimiter(per_server(_env("AC_HUB_PREDICT_RATE_LIMIT", "1200/minute")))
    spec = _env("AC_HUB_LOCKOUT", "10/300/900")
    lockout = SharedLockout(Session, spec) if Session is not None and replicas() > 1 else Lockout(spec)
    app.state.lockout = lockout

    @app.middleware("http")
    async def _protect(request, call_next):
        host = request.client.host if request.client else None
        https = request.url.scheme == "https"
        if not https and mode != "0" and mode not in ("false", "no") and (mode in ("1", "true", "yes") or not is_local(host)):
            if request.url.path in ("/health", "/livez", "/readyz"):
                pass                                          # load balancers probe over plain HTTP
            else:
                return JSONResponse({"detail": "This Hub only accepts HTTPS. Use https:// (tokens and data must not "
                                               "travel in clear text)."}, status_code=403)
        ip_key = "ip:" + (host or "unknown")
        wait = lockout.locked_for(ip_key)
        if wait:
            return JSONResponse({"detail": "Too many rejected credentials from this address; try again later."},
                                status_code=429, headers={"Retry-After": str(max(1, round(wait)))})
        path = request.url.path
        if path.startswith(("/api/", "/v1/", "/odata/", "/scim/")):
            limiter = predict_limit if path.startswith("/v1/predict/") else api_limit
            wait = limiter.check(caller_key(request))
            if wait:
                return JSONResponse({"detail": "Rate limit exceeded; slow down."}, status_code=429,
                                    headers={"Retry-After": str(max(1, round(wait)))})
        resp = await call_next(request)
        sent_cred = bool(request.headers.get("authorization") or request.headers.get("x-api-key")
                         or request.cookies.get("mlpilot_session"))
        if resp.status_code == 401 and sent_cred:
            if lockout.fail(ip_key) and on_lockout is not None:
                on_lockout(host, request.url.path)
        elif sent_cred and resp.status_code < 400:
            lockout.succeed(ip_key)
        if https and hsts > 0:
            resp.headers["Strict-Transport-Security"] = f"max-age={hsts}; includeSubDomains"
        return resp

    return lockout
