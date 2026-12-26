"""Operator tasks for a Hub install: back up and restore everything it keeps, check the schema.

``hub_backup`` copies the metadata database and the artifact store into one checksummed backup folder:
SQLite through its online backup API (safe while the Hub runs), PostgreSQL with ``pg_dump --format=custom``
(``pg_dump`` must be on PATH, same major version as the server). ``hub_restore`` verifies every checksum
before writing anything, then restores the artifacts and the database (``pg_restore --clean`` for
PostgreSQL). Stop the Hub servers before restoring.

Targets to aim for, measured by ``mlpilot dr-drill`` on your own data: RPO (data you can lose) = the time
between backups, so back up at least daily and keep 7-30 copies; RTO (time to recover) = the time
``hub restore`` takes plus starting the Hub, usually minutes for a few GB.
"""

from __future__ import annotations

import os
import shutil
import subprocess
import tempfile
from pathlib import Path
from urllib.parse import urlsplit


def _sqlite_path(url: str) -> str | None:
    if url.startswith("sqlite:///") and ":memory:" not in url:
        return url.split("///", 1)[1]
    return None


def _pg_env(url: str) -> tuple[list[str], dict]:
    """``pg_dump`` arguments and environment for a SQLAlchemy URL; the password goes in PGPASSWORD, not argv."""
    u = urlsplit(url.replace("postgresql+psycopg://", "postgresql://").replace("postgresql+psycopg2://", "postgresql://"))
    env = dict(os.environ)
    if u.password:
        env["PGPASSWORD"] = u.password
    args = ["--host", u.hostname or "localhost", "--port", str(u.port or 5432), "--username", u.username or "postgres",
            "--dbname", (u.path or "/").lstrip("/") or "postgres"]
    return args, env


def _tool(name: str) -> str:
    path = shutil.which(name)
    if not path:
        raise RuntimeError(f"{name} isn't on PATH: install the PostgreSQL client tools (same major version as the server)")
    return path


def hub_backup(database_url: str, artifact_root: str, dest: str | os.PathLike, *, label: str | None = None):
    """Back up the database and artifacts; returns the ``BackupManifest``."""
    from ..backup import backup
    sources = {"artifacts": artifact_root} if Path(artifact_root).exists() else {}
    db_file = _sqlite_path(database_url)
    if db_file:
        return backup(sources, dest, sqlite={"database": db_file}, label=label or "hub")
    if database_url.startswith("postgresql"):
        with tempfile.TemporaryDirectory() as tmp:
            dump = Path(tmp) / "hub.pgdump"
            args, env = _pg_env(database_url)
            subprocess.run([_tool("pg_dump"), "--format=custom", "--no-owner", "--file", str(dump), *args], check=True, env=env)  # noqa: S603
            return backup({**sources, "database_pgdump": str(dump)}, dest, label=label or "hub")
    raise ValueError("Only SQLite and PostgreSQL databases can be backed up here")


def hub_restore(backup_path, database_url: str, artifact_root: str, *, overwrite: bool = False) -> dict:
    """Verify, then restore the artifacts and the database from ``hub_backup`` output."""
    from ..backup import _manifest, restore, verify_backup
    bad = {k: v for k, v in verify_backup(backup_path).items() if v != "ok"}
    if bad:
        raise RuntimeError(f"The backup failed its checksum check, nothing was restored: {bad}")
    sources = _manifest(backup_path)["sources"]
    targets = {}
    if "artifacts" in sources:
        targets["artifacts"] = artifact_root
    db_file = _sqlite_path(database_url)
    if "database" in sources:
        if not db_file:
            raise ValueError("This backup holds a SQLite database; restore it to a sqlite:/// URL")
        targets["database"] = db_file
    done = restore(backup_path, targets, overwrite=overwrite)
    if "database_pgdump" in sources:
        if not database_url.startswith("postgresql"):
            raise ValueError("This backup holds a PostgreSQL dump; restore it to a postgresql URL")
        with tempfile.TemporaryDirectory() as tmp:
            restore(backup_path, {"database_pgdump": str(Path(tmp) / "hub.pgdump")}, overwrite=True)
            args, env = _pg_env(database_url)
            subprocess.run([_tool("pg_restore"), "--clean", "--if-exists", "--no-owner", *args, str(Path(tmp) / "hub.pgdump")],  # noqa: S603
                           check=True, env=env)
        done["database_pgdump"] = 1
    return done


__all__ = ["hub_backup", "hub_restore"]
