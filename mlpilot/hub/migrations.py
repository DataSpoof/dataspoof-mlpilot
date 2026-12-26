"""Versioned, recorded schema upgrades for the Hub database.

Every upgrade has a number and a name, and is applied once, in order, inside a transaction; the
``schema_migrations`` table records what ran and when. Before upgrading a SQLite file the Hub copies it
(``hub.db.pre-v3.bak``); for PostgreSQL take a ``pg_dump`` first (``mlpilot hub backup`` does). Several
Hub servers may start together: PostgreSQL upgrades run under an advisory lock, so only one applies them.

A database upgraded by a newer MLPilot refuses to start an older one (it might not understand the new
schema). There are no downgrades: restore the backup taken before the upgrade.

    mlpilot hub migrate --status      # current version and what's pending
    mlpilot hub migrate               # back up, then apply
"""

from __future__ import annotations

import datetime as _dt
from pathlib import Path
from typing import Callable

from sqlalchemy import inspect, text

TABLE = "schema_migrations"


def _add_columns(conn, columns: dict[str, dict[str, str]]) -> None:
    insp = inspect(conn)
    for table, cols in columns.items():
        if not insp.has_table(table):
            continue
        have = {c["name"] for c in insp.get_columns(table)}
        for col, ddl in cols.items():
            if col not in have:
                conn.execute(text(f'ALTER TABLE {table} ADD COLUMN "{col}" {ddl}'))


def _m1(conn) -> None:
    """Columns added between 2.2 and 2.4 (these used to be added on start-up without a record)."""
    _add_columns(conn, {
        "workspaces": {"org_id": "VARCHAR(32)", "sample": "BOOLEAN"},
        "users": {"org_id": "VARCHAR(32)", "totp_secret": "VARCHAR(200)", "totp_enabled": "BOOLEAN", "totp_last_step": "INTEGER"},
        "model_versions": {"artifact_bytes": "INTEGER", "risk": "VARCHAR(10)", "details": "JSON"},
        "datasets": {"zone": "VARCHAR(10)", "format": "VARCHAR(20)", "external": "BOOLEAN", "status": "VARCHAR(20)",
                     "environment": "VARCHAR(20)", "personal_data": "JSON", "purpose": "VARCHAR(300)",
                     "lawful_basis": "VARCHAR(50)", "retention_days": "INTEGER"},
        "deployments": {"name": "VARCHAR(100)", "config": "JSON"},
        "compute_clusters": {"config": "JSON"},
        "compute_jobs": {"schedule_id": "VARCHAR(32)"},
        "api_tokens": {"scopes": "JSON", "workspace": "VARCHAR(100)", "mfa": "BOOLEAN"},
    })


def _m2(conn) -> None:
    """Directory sync (SCIM) and custom roles: users.active / external_id, memberships.source; report deliveries."""
    _add_columns(conn, {"users": {"active": "BOOLEAN", "external_id": "VARCHAR(255)", "user_name": "VARCHAR(255)"},
                        "memberships": {"source": "VARCHAR(20)"},
                        "bi_reports": {"deliveries": "JSON"}})
    if inspect(conn).has_table("users"):
        conn.execute(text("UPDATE users SET active = :t WHERE active IS NULL"), {"t": True})
    if conn.dialect.name == "postgresql" and inspect(conn).has_table("memberships"):
        conn.execute(text("ALTER TABLE memberships ALTER COLUMN role TYPE VARCHAR(40)"))   # custom role names


#: (version, name, function) in order. Add new upgrades at the end; never change a released one.
MIGRATIONS: list[tuple[int, str, Callable]] = [
    (1, "columns added in 2.2-2.4", _m1),
    (2, "directory sync, custom roles and report delivery", _m2),
]
LATEST = MIGRATIONS[-1][0]


def _ensure_table(conn) -> None:
    conn.execute(text(f"CREATE TABLE IF NOT EXISTS {TABLE} (version INTEGER PRIMARY KEY, name VARCHAR(200) NOT NULL, "
                      "applied_at VARCHAR(40) NOT NULL)"))


def current(engine) -> int:
    with engine.connect() as conn:
        if not inspect(conn).has_table(TABLE):
            return 0
        return conn.execute(text(f"SELECT COALESCE(MAX(version), 0) FROM {TABLE}")).scalar() or 0


def applied(engine) -> list[dict]:
    with engine.connect() as conn:
        if not inspect(conn).has_table(TABLE):
            return []
        rows = conn.execute(text(f"SELECT version, name, applied_at FROM {TABLE} ORDER BY version")).all()
    return [{"version": v, "name": n, "applied_at": a} for v, n, a in rows]


def pending(engine) -> list[tuple[int, str]]:
    done = {r["version"] for r in applied(engine)}
    return [(v, n) for v, n, _ in MIGRATIONS if v not in done]


def check_not_newer(engine) -> None:
    v = current(engine)
    if v > LATEST:
        raise RuntimeError(f"This database was upgraded by a newer MLPilot (schema v{v}; this version knows up to v{LATEST}). "
                           "Upgrade MLPilot, or restore the backup taken before the upgrade.")


def backup_sqlite(url: str, version: int) -> Path | None:
    """Copy a SQLite database file before upgrading it (SQLite's online backup: safe while it is in use)."""
    import sqlite3
    path = url.split("///", 1)[-1] if url.startswith("sqlite:///") else None
    if not path or ":memory:" in url or not Path(path).is_file():
        return None
    dest = Path(f"{path}.pre-v{version}.bak")
    src, dst = sqlite3.connect(path), sqlite3.connect(dest)
    try:
        src.backup(dst)
    finally:
        dst.close()
        src.close()
    return dest


def upgrade(engine, *, url: str | None = None, backup: bool = True) -> list[int]:
    """Apply every pending upgrade; returns the versions applied (empty when up to date)."""
    todo = pending(engine)
    if not todo:
        return []
    fresh = not inspect(engine).has_table("users") or current(engine) == 0 and not _has_rows(engine)
    if backup and url and url.startswith("sqlite") and not fresh:
        backup_sqlite(url, todo[0][0])
    done = []
    with engine.begin() as conn:
        if conn.dialect.name == "postgresql":
            conn.execute(text("SELECT pg_advisory_xact_lock(724109)"))     # one server upgrades at a time
        _ensure_table(conn)
        have = {r[0] for r in conn.execute(text(f"SELECT version FROM {TABLE}")).all()}
        for version, name, fn in MIGRATIONS:
            if version in have:
                continue
            fn(conn)
            conn.execute(text(f"INSERT INTO {TABLE} (version, name, applied_at) VALUES (:v, :n, :a)"),
                         {"v": version, "n": name, "a": _dt.datetime.now(_dt.timezone.utc).isoformat(timespec="seconds")})
            done.append(version)
    return done


def _has_rows(engine) -> bool:
    with engine.connect() as conn:
        return bool(conn.execute(text("SELECT COUNT(*) FROM users")).scalar())


def status(engine) -> dict:
    return {"version": current(engine), "latest": LATEST, "applied": applied(engine),
            "pending": [{"version": v, "name": n} for v, n in pending(engine)]}


__all__ = ["MIGRATIONS", "LATEST", "current", "pending", "applied", "upgrade", "status", "check_not_newer", "backup_sqlite"]
