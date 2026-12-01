"""MLPilot Dataset Catalog: versions, snapshots, schema, partitions, lineage, permissions, quality and
lifecycle for large datasets - metadata only; the data stays in your object store / lake.

Backed by SQLite (a file) or any SQLAlchemy URL (PostgreSQL in production: ``Catalog("postgresql://...")``).

>>> cat = Catalog("catalog.db")
>>> v = cat.register("events", ds, owner="data-eng", tags=["pii"])       # snapshot: file manifest + schema
>>> cat.versions("events"); cat.snapshot("events", 3)                     # time travel: exact file list
>>> cat.diff("events", 2, 3)                                              # files added / removed / changed, schema
>>> cat.grant("events", "analyst@acme.com", "read"); cat.can("analyst@acme.com", "events", "read")
>>> cat.add_lineage("events_clean", inputs=["events"], job="clean_events")
>>> cat.set_policy("events", retention_days=365, tier_after_days=90)
>>> cat.search("customer")                                                # by name, tag, column
"""

from __future__ import annotations

import datetime as dt
import json

import polars as pl

_SCHEMA = [
    """CREATE TABLE IF NOT EXISTS datasets (name TEXT PRIMARY KEY, uri TEXT, owner TEXT, description TEXT, tags TEXT,
       modality TEXT, created_at TEXT, policy TEXT)""",
    """CREATE TABLE IF NOT EXISTS versions (name TEXT, version INTEGER, fingerprint TEXT, created_at TEXT, created_by TEXT,
       files INTEGER, bytes INTEGER, rows INTEGER, schema TEXT, partitions TEXT, quality TEXT, message TEXT,
       PRIMARY KEY (name, version))""",
    """CREATE TABLE IF NOT EXISTS snapshot_files (name TEXT, version INTEGER, path TEXT, size INTEGER, modified TEXT,
       partition TEXT)""",
    """CREATE TABLE IF NOT EXISTS lineage (output TEXT, input TEXT, job TEXT, at TEXT)""",
    """CREATE TABLE IF NOT EXISTS grants (name TEXT, principal TEXT, permission TEXT, granted_at TEXT,
       PRIMARY KEY (name, principal, permission))""",
]
_LEVELS = {"read": 1, "write": 2, "admin": 3}


def _now() -> str:
    return dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds")


class Catalog:
    def __init__(self, url: str = "mlpilot_catalog.db"):
        from sqlalchemy import create_engine, text
        if "://" not in url:
            url = f"sqlite:///{url}"
        self.engine = create_engine(url)
        self._text = text
        with self.engine.begin() as con:
            for stmt in _SCHEMA:
                con.execute(text(stmt))

    def _q(self, sql: str, params: dict | None = None, *, fetch: bool = True):
        with self.engine.begin() as con:
            res = con.execute(self._text(sql), params or {})
            return [dict(r._mapping) for r in res] if fetch and res.returns_rows else None

    # -- datasets and versions -----------------------------------------------------
    def register(self, name: str, dataset, *, owner: str | None = None, description: str = "", tags=None,
                 message: str = "", quality: dict | None = None, created_by: str | None = None, count_rows: bool = True) -> dict:
        """Record a new version (a snapshot of the dataset's exact files and schema). Unchanged data returns
        the latest version instead of creating a new one."""
        fp = dataset.fingerprint()
        existing = self._q("SELECT * FROM datasets WHERE name=:n", {"n": name})
        if not existing:
            self._q("INSERT INTO datasets VALUES (:n,:u,:o,:d,:t,:m,:c,:p)",
                    {"n": name, "u": dataset.uri, "o": owner or created_by, "d": description, "t": json.dumps(list(tags or [])),
                     "m": dataset.modality, "c": _now(), "p": json.dumps({})}, fetch=False)
            if owner:
                self.grant(name, owner, "admin")
        latest = self._q("SELECT * FROM versions WHERE name=:n ORDER BY version DESC LIMIT 1", {"n": name})
        if latest and latest[0]["fingerprint"] == fp:
            return latest[0]
        version = (latest[0]["version"] + 1) if latest else 1
        schema = dataset.schema() if dataset.tabular_files else {}
        rows = None
        if count_rows and dataset.tabular_files:
            try:
                rows = dataset.count_rows(exact=False)
            except Exception:  # noqa: BLE001
                rows = None
        parts = sorted({json.dumps(f.partition, sort_keys=True) for f in dataset.files if f.partition})
        rec = {"n": name, "v": version, "f": fp, "c": _now(), "b": created_by or _user(), "nf": len(dataset.files),
               "by": dataset.total_bytes, "r": rows, "s": json.dumps(schema), "p": json.dumps(parts[:1000]),
               "q": json.dumps(quality or {}, default=str), "m": message}
        self._q("INSERT INTO versions VALUES (:n,:v,:f,:c,:b,:nf,:by,:r,:s,:p,:q,:m)", rec, fetch=False)
        with self.engine.begin() as con:
            con.execute(self._text("INSERT INTO snapshot_files VALUES (:n,:v,:p,:s,:m,:pt)"),
                        [{"n": name, "v": version, "p": f.path, "s": f.size, "m": f.modified, "pt": json.dumps(f.partition)}
                         for f in dataset.files])
        return self._q("SELECT * FROM versions WHERE name=:n AND version=:v", {"n": name, "v": version})[0]

    def datasets(self) -> pl.DataFrame:
        rows = self._q("""SELECT d.name, d.uri, d.owner, d.modality, d.tags, MAX(v.version) AS latest, SUM(v.bytes) AS bytes_all
                          FROM datasets d LEFT JOIN versions v ON v.name = d.name GROUP BY d.name, d.uri, d.owner, d.modality, d.tags""")
        return pl.DataFrame(rows, infer_schema_length=None) if rows else pl.DataFrame()

    def versions(self, name: str) -> pl.DataFrame:
        rows = self._q("SELECT version, fingerprint, created_at, created_by, files, bytes, rows, message FROM versions "
                       "WHERE name=:n ORDER BY version", {"n": name})
        return pl.DataFrame(rows, infer_schema_length=None)

    def get(self, name: str, version: int | None = None) -> dict:
        q = "SELECT * FROM versions WHERE name=:n " + ("AND version=:v" if version else "ORDER BY version DESC LIMIT 1")
        rows = self._q(q, {"n": name, "v": version})
        if not rows:
            raise KeyError(f"{name} v{version or 'latest'} not in the catalog")
        r = rows[0]
        r["schema"] = json.loads(r["schema"] or "{}")
        r["quality"] = json.loads(r["quality"] or "{}")
        r["partitions"] = json.loads(r["partitions"] or "[]")
        return r

    def snapshot(self, name: str, version: int | None = None):
        """The exact files of a version, as a ``BigDataset`` (time travel; files must still exist)."""
        from .dataset import BigDataset
        from .storage import FileInfo, Storage
        v = self.get(name, version)
        rows = self._q("SELECT * FROM snapshot_files WHERE name=:n AND version=:v", {"n": name, "v": v["version"]})
        files = [FileInfo(r["path"], r["size"], None, r["modified"], json.loads(r["partition"] or "{}")) for r in rows]
        from .storage import file_format
        for f in files:
            f.format = file_format(f.path)
        uri = self._q("SELECT uri FROM datasets WHERE name=:n", {"n": name})[0]["uri"]
        return BigDataset(files, storage=Storage(uri) if uri else None, uri=uri)

    def diff(self, name: str, a: int, b: int) -> dict:
        def files(v):
            return {r["path"]: (r["size"], r["modified"]) for r in
                    self._q("SELECT path, size, modified FROM snapshot_files WHERE name=:n AND version=:v", {"n": name, "v": v})}
        fa, fb = files(a), files(b)
        sa, sb = self.get(name, a)["schema"], self.get(name, b)["schema"]
        return {"added_files": sorted(set(fb) - set(fa)), "removed_files": sorted(set(fa) - set(fb)),
                "changed_files": sorted(p for p in set(fa) & set(fb) if fa[p] != fb[p]),
                "added_columns": sorted(set(sb) - set(sa)), "removed_columns": sorted(set(sa) - set(sb)),
                "retyped_columns": sorted(c for c in set(sa) & set(sb) if sa[c] != sb[c])}

    def set_quality(self, name: str, version: int, quality: dict):
        self._q("UPDATE versions SET quality=:q WHERE name=:n AND version=:v",
                {"q": json.dumps(quality, default=str), "n": name, "v": version}, fetch=False)

    def search(self, text: str) -> pl.DataFrame:
        """Datasets whose name, description, tags or column names contain ``text``."""
        t = f"%{text.lower()}%"
        rows = self._q("""SELECT DISTINCT d.name, d.uri, d.owner, d.tags FROM datasets d LEFT JOIN versions v ON v.name = d.name
                          WHERE lower(d.name) LIKE :t OR lower(d.description) LIKE :t OR lower(d.tags) LIKE :t
                          OR lower(v.schema) LIKE :t""", {"t": t})
        return pl.DataFrame(rows) if rows else pl.DataFrame(schema={"name": pl.String, "uri": pl.String, "owner": pl.String, "tags": pl.String})

    # -- lineage ------------------------------------------------------------------------
    def add_lineage(self, output: str, *, inputs, job: str | None = None):
        with self.engine.begin() as con:
            con.execute(self._text("INSERT INTO lineage VALUES (:o,:i,:j,:a)"),
                        [{"o": output, "i": i, "j": job, "a": _now()} for i in inputs])

    def upstream(self, name: str) -> list:
        """Every dataset ``name`` depends on, transitively."""
        seen, todo = set(), [name]
        while todo:
            cur = todo.pop()
            for r in self._q("SELECT input FROM lineage WHERE output=:o", {"o": cur}):
                if r["input"] not in seen:
                    seen.add(r["input"])
                    todo.append(r["input"])
        return sorted(seen)

    def downstream(self, name: str) -> list:
        seen, todo = set(), [name]
        while todo:
            cur = todo.pop()
            for r in self._q("SELECT output FROM lineage WHERE input=:i", {"i": cur}):
                if r["output"] not in seen:
                    seen.add(r["output"])
                    todo.append(r["output"])
        return sorted(seen)

    # -- permissions ----------------------------------------------------------------------
    def grant(self, name: str, principal: str, permission: str = "read"):
        if permission not in _LEVELS:
            raise ValueError("permission must be read, write or admin")
        self._q("DELETE FROM grants WHERE name=:n AND principal=:p AND permission=:perm",
                {"n": name, "p": principal, "perm": permission}, fetch=False)
        self._q("INSERT INTO grants VALUES (:n,:p,:perm,:a)", {"n": name, "p": principal, "perm": permission, "a": _now()}, fetch=False)

    def revoke(self, name: str, principal: str, permission: str | None = None):
        if permission:
            self._q("DELETE FROM grants WHERE name=:n AND principal=:p AND permission=:perm",
                    {"n": name, "p": principal, "perm": permission}, fetch=False)
        else:
            self._q("DELETE FROM grants WHERE name=:n AND principal=:p", {"n": name, "p": principal}, fetch=False)

    def can(self, principal: str, name: str, permission: str = "read") -> bool:
        rows = self._q("SELECT permission FROM grants WHERE name=:n AND principal IN (:p, '*')", {"n": name, "p": principal})
        return any(_LEVELS[r["permission"]] >= _LEVELS[permission] for r in rows)

    def require(self, principal: str, name: str, permission: str = "read"):
        if not self.can(principal, name, permission):
            raise PermissionError(f"{principal} has no {permission} access to dataset '{name}'")

    # -- lifecycle --------------------------------------------------------------------------
    def set_policy(self, name: str, *, retention_days: int | None = None, tier_after_days: int | None = None,
                   keep_versions: int | None = None, encryption: str | None = None, pii: bool | None = None):
        cur = json.loads(self._q("SELECT policy FROM datasets WHERE name=:n", {"n": name})[0]["policy"] or "{}")
        cur.update({k: v for k, v in {"retention_days": retention_days, "tier_after_days": tier_after_days,
                                      "keep_versions": keep_versions, "encryption": encryption, "pii": pii}.items() if v is not None})
        self._q("UPDATE datasets SET policy=:p WHERE name=:n", {"p": json.dumps(cur), "n": name}, fetch=False)
        return cur

    def policy(self, name: str) -> dict:
        return json.loads(self._q("SELECT policy FROM datasets WHERE name=:n", {"n": name})[0]["policy"] or "{}")

    def lifecycle_plan(self, name: str, *, now: dt.datetime | None = None) -> pl.DataFrame:
        """What the dataset's policy says should happen now: versions to expire, files to tier or delete
        (a plan only - apply it with ``governance.apply_lifecycle`` after review)."""
        pol = self.policy(name)
        now = now or dt.datetime.now(dt.timezone.utc)
        rows = []
        vers = self._q("SELECT version, created_at FROM versions WHERE name=:n ORDER BY version DESC", {"n": name})
        keep = pol.get("keep_versions")
        for i, v in enumerate(vers):
            age = (now - dt.datetime.fromisoformat(v["created_at"])).days
            if keep is not None and i >= keep:
                rows.append({"version": v["version"], "action": "expire_version", "reason": f"keep_versions={keep}", "age_days": age})
            elif pol.get("retention_days") is not None and age > pol["retention_days"]:
                rows.append({"version": v["version"], "action": "delete", "reason": f"older than {pol['retention_days']} days", "age_days": age})
            elif pol.get("tier_after_days") is not None and age > pol["tier_after_days"]:
                rows.append({"version": v["version"], "action": "move_to_cold_tier", "reason": f"older than {pol['tier_after_days']} days",
                             "age_days": age})
        return pl.DataFrame(rows, schema={"version": pl.Int64, "action": pl.String, "reason": pl.String, "age_days": pl.Int64})

    def expire_version(self, name: str, version: int):
        """Remove a version's metadata (the files themselves are handled by the storage lifecycle)."""
        self._q("DELETE FROM snapshot_files WHERE name=:n AND version=:v", {"n": name, "v": version}, fetch=False)
        self._q("DELETE FROM versions WHERE name=:n AND version=:v", {"n": name, "v": version}, fetch=False)


def _user() -> str:
    import getpass
    import os
    try:
        return os.environ.get("AC_USER") or getpass.getuser()
    except Exception:  # noqa: BLE001
        return "unknown"
