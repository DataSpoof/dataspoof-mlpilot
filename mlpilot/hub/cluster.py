"""Running several Hub servers behind a load balancer.

What every server shares through the database:

* **sessions and tokens** (already in the database);
* **the sign-in lockout** (``SharedLockout``): ten bad credentials from one address lock it out on every
  server, not just the one that saw them;
* **leases** (``acquire_lease``): one server at a time runs the scheduler (scheduled jobs, reports,
  dashboard refreshes), the others stand by and take over within ``AC_HUB_LEASE_SECONDS`` (default 60) if
  it stops.

What stays per server: rate limits (each server allows ``limit / AC_HUB_REPLICAS``, so the total is about
the configured limit) and notebook kernels (route ``/api/kernels`` and ``/api/notebooks`` with sticky
sessions on the load balancer; see the high-availability guide).
"""

from __future__ import annotations

import datetime as _dt
import os
import socket
import threading
import time
import uuid

from sqlalchemy import delete, select, update
from sqlalchemy.exc import IntegrityError

from .db import Counter, Lease, utcnow

SERVER_ID = f"{socket.gethostname()}:{os.getpid()}:{uuid.uuid4().hex[:6]}"


def replicas() -> int:
    try:
        return max(1, int(os.environ.get("AC_HUB_REPLICAS", "1")))
    except ValueError:
        return 1


def per_server(spec: str) -> str:
    """``"600/minute"`` with three replicas: ``"200/minute"`` on each server."""
    n = replicas()
    if n == 1:
        return spec
    count, per = spec.replace(" ", "").split("/")
    return f"{max(1, round(float(count) / n))}/{per}"


def acquire_lease(Session, name: str, holder: str = SERVER_ID, ttl: float | None = None) -> bool:
    """Take or renew the lease ``name``; True while this holder has it."""
    ttl = float(os.environ.get("AC_HUB_LEASE_SECONDS", "60")) if ttl is None else ttl
    now = utcnow()
    until = now + _dt.timedelta(seconds=ttl)
    with Session() as s:
        res = s.execute(update(Lease).where(Lease.name == name, (Lease.holder == holder) | (Lease.expires_at < now))
                        .values(holder=holder, expires_at=until))
        if res.rowcount:
            s.commit()
            return True
        if s.get(Lease, name) is not None:
            return False
        s.add(Lease(name=name, holder=holder, expires_at=until))
        try:
            s.commit()
            return True
        except IntegrityError:          # another server inserted it first
            s.rollback()
            return False


def lease_holder(Session, name: str) -> dict | None:
    with Session() as s:
        row = s.get(Lease, name)
        if row is None:
            return None
        exp = row.expires_at if row.expires_at.tzinfo else row.expires_at.replace(tzinfo=_dt.timezone.utc)
        return {"holder": row.holder, "expires_at": exp.isoformat(), "active": exp > utcnow()}


def release_lease(Session, name: str, holder: str = SERVER_ID) -> None:
    with Session() as s:
        s.execute(delete(Lease).where(Lease.name == name, Lease.holder == holder))
        s.commit()


def _bump(Session, key: str, window_seconds: float, now: float) -> int:
    win = int(now // window_seconds)
    exp = _dt.datetime.fromtimestamp((win + 1) * window_seconds, _dt.timezone.utc)
    with Session() as s:
        res = s.execute(update(Counter).where(Counter.key == key, Counter.window == win).values(count=Counter.count + 1))
        if not res.rowcount:
            s.add(Counter(key=key, window=win, count=1, expires_at=exp))
            try:
                s.commit()
            except IntegrityError:
                s.rollback()
                s.execute(update(Counter).where(Counter.key == key, Counter.window == win).values(count=Counter.count + 1))
                s.commit()
        else:
            s.commit()
        # the current and previous windows together approximate a sliding window
        rows = s.scalars(select(Counter.count).where(Counter.key == key, Counter.window.in_((win, win - 1)))).all()
        return int(sum(rows))


class SharedLockout:
    """``protection.Lockout`` with its counts in the database, so every server sees every failure."""

    def __init__(self, Session, spec: str = "10/300/900"):
        try:
            n, window, lock = (float(x) for x in spec.split("/"))
        except ValueError:
            raise ValueError(f"AC_HUB_LOCKOUT must look like '10/300/900', got {spec!r}") from None
        self.Session, self.limit, self.window, self.lock_for = Session, int(n), window, lock
        self._cache: dict[str, float] = {}         # address -> locked until (wall clock), saves a query per request
        self._checked: dict[str, float] = {}
        self.mutex = threading.Lock()

    def locked_for(self, client: str, now: float | None = None) -> float:
        now = time.time() if now is None else now
        with self.mutex:
            until = self._cache.get(client, 0.0)
            if until > now:
                return until - now
            if now - self._checked.get(client, 0.0) < 2.0:      # re-read the database at most every 2 s per address
                return 0.0
            self._checked[client] = now
            if len(self._checked) > 50_000:
                self._checked.clear()
        with self.Session() as s:
            row = s.scalars(select(Counter).where(Counter.key == f"lock:{client}").order_by(Counter.expires_at.desc())).first()
        if row is None:
            return 0.0
        exp = row.expires_at if row.expires_at.tzinfo else row.expires_at.replace(tzinfo=_dt.timezone.utc)
        until = exp.timestamp()
        if until <= now:
            return 0.0
        with self.mutex:
            self._cache[client] = until
        return until - now

    def fail(self, client: str, now: float | None = None) -> bool:
        now = time.time() if now is None else now
        if _bump(self.Session, f"fail:{client}", self.window, now) < self.limit:
            return False
        until = _dt.datetime.fromtimestamp(now + self.lock_for, _dt.timezone.utc)
        with self.Session() as s:
            s.execute(delete(Counter).where(Counter.key.in_((f"fail:{client}", f"lock:{client}"))))
            s.add(Counter(key=f"lock:{client}", window=int(now), count=1, expires_at=until))
            s.commit()
        with self.mutex:
            self._cache[client] = now + self.lock_for
        return True

    def succeed(self, client: str) -> None:
        with self.Session() as s:
            s.execute(delete(Counter).where(Counter.key == f"fail:{client}"))
            s.commit()


def prune(Session) -> int:
    """Delete expired counters and leases (the scheduler calls this)."""
    now = utcnow()
    with Session() as s:
        n = s.execute(delete(Counter).where(Counter.expires_at < now)).rowcount or 0
        s.commit()
    return n


__all__ = ["SERVER_ID", "replicas", "per_server", "acquire_lease", "release_lease", "lease_holder", "SharedLockout", "prune"]
