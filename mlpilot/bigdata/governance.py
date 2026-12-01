"""Security and governance for large jobs.

The platform pieces already in MLPilot are reused, not duplicated: the Hub provides multi-tenant
workspaces, RBAC, OIDC SSO (SAML through your IdP's OIDC bridge), API tokens and a hash-chained audit
log, with OPA policy as code (``mlpilot.hub``); ``mlpilot.secretstore`` resolves Vault / AWS Secrets
Manager / env / file references; ``mlpilot.lineage`` emits OpenLineage. This module adds what large
data jobs need on top:

* ``encrypt_file`` / ``decrypt_file`` - AES-256-GCM envelope encryption of artifacts at rest, key from a
  secret reference (``vault://...``, ``aws-sm://...``, ``env://...``); or use the bucket's KMS (S3 SSE-KMS)
  via storage options.
* ``pii_masker`` - a ``DataFrame -> DataFrame`` step that detects and masks emails, phones, card numbers,
  IBANs, IPs and national ids in text columns; plug it into any ``Job`` so sensitive values never
  reach the output.
* ``TenantQuota`` - per-tenant limits (bytes per job, concurrent workers, jobs per day) enforced by ``Job``.
* ``apply_lifecycle`` - apply a catalog lifecycle plan (expire versions, delete or tier files) with a
  dry run by default.
* ``Policy`` - allow / deny rules for operations on datasets (e.g. "no export of datasets tagged pii",
  "training on 'health' data only in region eu"), checked before a job starts.
* TLS in transit: object stores use HTTPS endpoints by default; ``require_tls(storage_options)`` refuses
  plain-HTTP endpoints.
"""

from __future__ import annotations

import base64
import dataclasses
import datetime as dt
import json
import os
import re
from pathlib import Path

import polars as pl

# ── encryption at rest ──────────────────────────────────────────────────────


def _key(key_ref: str) -> bytes:
    from ..secretstore import resolve
    raw = resolve(key_ref)
    if raw is None:
        raise ValueError(f"no key at {key_ref}")
    try:
        k = base64.b64decode(raw, validate=True)
    except Exception:  # noqa: BLE001
        k = raw.encode() if isinstance(raw, str) else raw
    if len(k) not in (16, 24, 32):
        import hashlib
        k = hashlib.sha256(k).digest()
    return k


def generate_key() -> str:
    """A new random AES-256 key, base64 (store it in your secret manager, never next to the data)."""
    return base64.b64encode(os.urandom(32)).decode()


def encrypt_file(src, dst, *, key_ref: str, chunk: int = 16 * 1024 * 1024) -> Path:
    """AES-256-GCM, chunked (bounded memory for any file size): header + per-chunk nonce + tag."""
    from cryptography.hazmat.primitives.ciphers.aead import AESGCM
    aes = AESGCM(_key(key_ref))
    dst = Path(dst)
    dst.parent.mkdir(parents=True, exist_ok=True)
    with open(src, "rb") as fi, open(dst, "wb") as fo:
        fo.write(b"MLPENC1\n")
        i = 0
        while True:
            block = fi.read(chunk)
            if not block:
                break
            nonce = os.urandom(12)
            ct = aes.encrypt(nonce, block, i.to_bytes(8, "big"))
            fo.write(len(ct).to_bytes(8, "big") + nonce + ct)
            i += 1
    return dst


def decrypt_file(src, dst, *, key_ref: str) -> Path:
    from cryptography.hazmat.primitives.ciphers.aead import AESGCM
    aes = AESGCM(_key(key_ref))
    dst = Path(dst)
    with open(src, "rb") as fi, open(dst, "wb") as fo:
        if fi.read(8) != b"MLPENC1\n":
            raise ValueError("not an MLPilot-encrypted file")
        i = 0
        while True:
            head = fi.read(8)
            if not head:
                break
            n = int.from_bytes(head, "big")
            nonce = fi.read(12)
            fo.write(aes.decrypt(nonce, fi.read(n), i.to_bytes(8, "big")))   # raises on tampering
            i += 1
    return dst


def require_tls(storage_options: dict | None):
    """Refuse plain-HTTP object-store endpoints (encryption in transit)."""
    opts = storage_options or {}
    for k in ("endpoint_url", "client_kwargs"):
        v = opts.get(k)
        url = v.get("endpoint_url") if isinstance(v, dict) else v
        if isinstance(url, str) and url.lower().startswith("http://"):
            raise PermissionError(f"plain-HTTP endpoint {url!r} refused: use https")
    return True


# ── PII masking ──────────────────────────────────────────────────────────────

PII_PATTERNS = {    # most specific first: each span is masked (and counted) by the first kind that matches
    "email": r"[\w.+-]+@[\w-]+(?:\.[\w-]+)+",
    "card": r"(?<!\d)(?:\d[ -]?){13,19}(?!\d)",
    "aadhaar": r"(?<!\d)(?<!\d[\s-])\d{4}\s\d{4}\s\d{4}(?![\s-]?\d)",
    "ssn": r"\b\d{3}-\d{2}-\d{4}\b",
    "iban": r"\b[A-Z]{2}\d{2}[A-Z0-9]{11,30}\b",
    "pan": r"\b[A-Z]{5}\d{4}[A-Z]\b",
    "ip": r"\b(?:\d{1,3}\.){3}\d{1,3}\b",
    "phone": r"(?<![\w+])\+?\d{1,3}[\s-]?(?:\(?\d{2,5}\)?[\s-]?)\d{3,5}[\s-]?\d{3,5}(?!\w)",
}


_RX = {k: re.compile(v) for k, v in PII_PATTERNS.items()}     # Python regex: the patterns use look-arounds


class PIIMasker:
    """Mask PII in string columns (``columns=None``: every string column). ``mode``: ``token`` (``<email>``),
    ``hash`` (salted SHA-256, joinable but not reversible) or ``drop_column`` for listed ``drop`` columns."""

    def __init__(self, columns=None, *, kinds=None, mode: str = "token", salt: str = "", drop=()):
        self.columns, self.kinds, self.mode, self.salt, self.drop = columns, list(kinds or PII_PATTERNS), mode, salt, tuple(drop)

    def __call__(self, df: pl.DataFrame) -> pl.DataFrame:
        df = df.drop([c for c in self.drop if c in df.columns])
        cols = self.columns or [c for c, t in df.schema.items() if t == pl.String]
        fn = self._hash_text if self.mode == "hash" else self._token_text
        exprs = [pl.col(c).map_elements(fn, return_dtype=pl.String).alias(c) for c in cols if c in df.columns]
        return df.with_columns(exprs) if exprs else df

    def _token_text(self, text):
        if text is None:
            return None
        for kind in self.kinds:
            text = _RX[kind].sub(f"<{kind}>", text)
        return text

    def _hash_text(self, text):
        """Each PII value -> ``<kind:sha256(salt + value)[:12]>``: equal values stay joinable, none is recoverable."""
        import hashlib
        if text is None:
            return None
        for kind in self.kinds:
            text = _RX[kind].sub(lambda m, k=kind: f"<{k}:{hashlib.sha256((self.salt + m.group()).encode()).hexdigest()[:12]}>", text)
        return text

    def scan(self, df: pl.DataFrame) -> dict:
        """How many values of each PII kind each string column contains."""
        out: dict = {}
        for c, t in df.schema.items():
            if t != pl.String:
                continue
            values = [v for v in df[c].to_list() if v]
            for kind in self.kinds:     # same order as masking, so overlapping spans count once
                n = sum(len(_RX[kind].findall(v)) for v in values)
                if n:
                    out.setdefault(c, {})[kind] = n
                values = [_RX[kind].sub("\x00", v) for v in values]
        return out


def pii_masker(columns=None, **kw) -> PIIMasker:
    return PIIMasker(columns, **kw)


# ── quotas and policies ──────────────────────────────────────────────────────

class QuotaExceeded(PermissionError):
    pass


@dataclasses.dataclass
class TenantQuota:
    """Per-tenant limits checked when a job starts (``Job(..., tenant="acme", quota=quota)``)."""
    max_bytes_per_job: dict = dataclasses.field(default_factory=dict)      # tenant -> bytes
    max_workers: dict = dataclasses.field(default_factory=dict)
    max_jobs_per_day: dict = dataclasses.field(default_factory=dict)
    default_bytes: int | None = None
    default_workers: int | None = None
    ledger_file: str = ".mlpilot_quota.json"

    def check_job(self, tenant: str | None, *, bytes_: int = 0, workers: int | None = None):
        from .memory import format_size, parse_size
        t = tenant or "default"
        limit = parse_size(self.max_bytes_per_job.get(t, self.default_bytes))
        if limit and bytes_ > limit:
            raise QuotaExceeded(f"tenant '{t}': job reads {format_size(bytes_)} > quota {format_size(limit)}")
        wl = self.max_workers.get(t, self.default_workers)
        if wl and workers and workers > wl:
            raise QuotaExceeded(f"tenant '{t}': {workers} workers > quota {wl}")
        jl = self.max_jobs_per_day.get(t)
        if jl:
            p = Path(self.ledger_file)
            led = json.loads(p.read_text()) if p.exists() else {}
            day = dt.date.today().isoformat()
            n = led.get(t, {}).get(day, 0)
            if n >= jl:
                raise QuotaExceeded(f"tenant '{t}': {n} jobs today >= quota {jl}")
            led.setdefault(t, {})[day] = n + 1
            p.write_text(json.dumps(led))
        return True


@dataclasses.dataclass
class Rule:
    effect: str                     # allow / deny
    operation: str                  # read / write / train / export / * ...
    tags: tuple = ()                # applies to datasets with any of these tags (empty: all)
    principals: tuple = ()          # applies to these principals (empty: all)
    condition: str | None = None    # e.g. "region == 'eu'"
    reason: str = ""


class Policy:
    """Deny-overrides rules for dataset operations.

    >>> pol = Policy([Rule("deny", "export", tags=("pii",), reason="PII never leaves the lake"),
    ...               Rule("deny", "train", tags=("health",), condition="region != 'eu'")])
    >>> pol.check("export", dataset_tags=["pii"], principal="bob")   # raises PermissionError
    """

    def __init__(self, rules=()):
        self.rules = list(rules)

    def evaluate(self, operation: str, *, dataset_tags=(), principal: str | None = None, context: dict | None = None) -> tuple:
        ctx = context or {}
        allowed, reasons = True, []
        for r in self.rules:
            if r.operation not in (operation, "*"):
                continue
            if r.tags and not set(r.tags) & set(dataset_tags):
                continue
            if r.principals and principal not in r.principals:
                continue
            if r.condition:
                from ..domains.expr import row_mask
                try:
                    if not bool(row_mask(r.condition, pl.DataFrame([ctx]), {k: k for k in ctx})[0]):
                        continue
                except Exception:  # noqa: BLE001 - a condition that can't be evaluated counts as matching (fail closed)
                    pass
            if r.effect == "deny":
                allowed = False
                reasons.append(r.reason or f"{operation} denied by policy")
        return allowed, reasons

    def check(self, operation: str, **kw):
        ok, reasons = self.evaluate(operation, **kw)
        if not ok:
            raise PermissionError("; ".join(reasons))
        return True


def apply_lifecycle(catalog, name: str, *, dry_run: bool = True, delete_files: bool = False, cold_storage_class: str = "GLACIER_IR") -> pl.DataFrame:
    """Apply ``catalog.lifecycle_plan(name)``. Dry run by default: returns what would happen. With
    ``dry_run=False`` versions are expired in the catalog; files are deleted only with ``delete_files=True``
    and only if no newer version still references them. Tiering on S3 sets the storage class."""
    plan = catalog.lifecycle_plan(name)
    if dry_run or plan.height == 0:
        return plan.with_columns(pl.lit("planned" if dry_run else "nothing to do").alias("status"))
    status = []
    keep_paths = set()
    for r in catalog.versions(name).iter_rows(named=True):
        if r["version"] not in set(plan.filter(pl.col("action").is_in(["delete", "expire_version"]))["version"].to_list()):
            keep_paths |= {f.path for f in catalog.snapshot(name, r["version"]).files}
    for r in plan.iter_rows(named=True):
        if r["action"] in ("delete", "expire_version"):
            if delete_files and r["action"] == "delete":
                snap = catalog.snapshot(name, r["version"])
                for f in snap.files:
                    if f.path not in keep_paths and snap.storage is not None and snap.storage.exists(f.path):
                        snap.storage.delete(f.path)
            catalog.expire_version(name, r["version"])
            status.append("done")
        elif r["action"] == "move_to_cold_tier":
            snap = catalog.snapshot(name, r["version"])
            if snap.storage is not None and snap.storage.protocol in ("s3", "s3a"):
                for f in snap.files:
                    key = f.path.split("://", 1)[1]
                    bucket, k = key.split("/", 1)
                    snap.storage.fs.call_s3("copy_object", Bucket=bucket, Key=k, CopySource={"Bucket": bucket, "Key": k},
                                            StorageClass=cold_storage_class, MetadataDirective="COPY")
                status.append("done")
            else:
                status.append("skipped: tiering needs an object store with storage classes")
    return plan.with_columns(pl.Series("status", status))


def compile_regex(kind: str) -> re.Pattern:
    return re.compile(PII_PATTERNS[kind])
