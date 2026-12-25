"""Artifact storage for the Hub: a local/NFS directory, or object storage via fsspec
(``s3://bucket/prefix`` with s3fs, ``gs://`` with gcsfs, ``az://`` / ``abfs://`` with adlfs).

Artifacts are stored as immutable ``.tar.gz`` blobs keyed by workspace / model / version, each
with its SHA-256 recorded in the database and re-checked on download.

Encryption at rest: set ``AC_HUB_ENCRYPTION_KEY`` (or a secret reference to it) and every artifact and dataset
is written encrypted with AES-256-GCM, so a copied disk, backup or bucket reveals nothing. Generate a key with
``mlpilot hub new-key``. To rotate, put the new key first and keep the old ones after it, comma-separated:
new blobs use the first key, old ones still open. Blobs written before encryption was turned on are read as
they are."""

from __future__ import annotations

import base64
import hashlib
import io
import os
import secrets
import tarfile
from pathlib import Path, PurePosixPath


def tar_directory(path) -> bytes:
    """A model directory as a deterministic .tar.gz (sorted entries, no owner/time metadata)."""
    path = Path(path)
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:gz", compresslevel=6) as tar:
        for f in sorted(p for p in path.rglob("*") if p.is_file()):
            info = tarfile.TarInfo(f.relative_to(path).as_posix())
            data = f.read_bytes()
            info.size, info.mtime, info.mode = len(data), 0, 0o644
            tar.addfile(info, io.BytesIO(data))
    return buf.getvalue()


def untar_to(blob: bytes, dest) -> Path:
    """Extract an artifact safely: only regular files, no absolute paths, no '..' (zip-slip)."""
    dest = Path(dest)
    dest.mkdir(parents=True, exist_ok=True)
    root = dest.resolve()
    with tarfile.open(fileobj=io.BytesIO(blob), mode="r:gz") as tar:
        for m in tar.getmembers():
            if not m.isfile():
                continue
            target = (dest / m.name).resolve()
            if root not in target.parents:
                raise ValueError(f"Unsafe path in artifact: {m.name}")
            target.parent.mkdir(parents=True, exist_ok=True)
            src = tar.extractfile(m)
            target.write_bytes(src.read() if src else b"")
    return dest


def sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


MAGIC = b"MLPENC1\x00"


def new_key() -> str:
    """A fresh 256-bit key, base64url-encoded, for ``AC_HUB_ENCRYPTION_KEY``."""
    return base64.urlsafe_b64encode(secrets.token_bytes(32)).decode().rstrip("=")


class Encryptor:
    """AES-256-GCM with key ids, so keys can be rotated: ``Encryptor("newkey,oldkey")``."""

    def __init__(self, spec: str):
        from cryptography.hazmat.primitives.ciphers.aead import AESGCM
        self.keys: dict = {}
        self.first = None
        for part in (p.strip() for p in spec.split(",") if p.strip()):
            try:
                raw = base64.urlsafe_b64decode(part + "=" * (-len(part) % 4))
            except Exception:  # noqa: BLE001
                raw = b""
            if len(raw) != 32:
                raise ValueError("AC_HUB_ENCRYPTION_KEY must be 32 random bytes, base64url-encoded "
                                 "(make one with `mlpilot hub new-key`)")
            kid = hashlib.sha256(raw).digest()[:8]
            self.keys[kid] = AESGCM(raw)
            self.first = self.first or kid
        if not self.keys:
            raise ValueError("AC_HUB_ENCRYPTION_KEY is empty")

    def seal(self, blob: bytes) -> bytes:
        nonce = secrets.token_bytes(12)
        return MAGIC + self.first + nonce + self.keys[self.first].encrypt(nonce, blob, MAGIC + self.first)

    def open(self, data: bytes) -> bytes:
        if not data.startswith(MAGIC):
            return data                                   # written before encryption was turned on
        kid, nonce, body = data[8:16], data[16:28], data[28:]
        aes = self.keys.get(kid)
        if aes is None:
            raise ValueError("This artifact was encrypted with a key that isn't in AC_HUB_ENCRYPTION_KEY")
        from cryptography.exceptions import InvalidTag
        try:
            return aes.decrypt(nonce, body, MAGIC + kid)
        except InvalidTag:
            raise ValueError("This artifact failed its integrity check: it was modified or corrupted") from None

    @classmethod
    def from_env(cls):
        from ..secretstore import resolve
        spec = resolve(os.environ.get("AC_HUB_ENCRYPTION_KEY"))
        return cls(spec) if spec else None


class ArtifactStore:
    """``ArtifactStore("/var/lib/hub/artifacts")`` or ``ArtifactStore("s3://ml-artifacts/hub")``."""

    def __init__(self, root: str, *, encryptor: "Encryptor | None | bool" = True):
        self.crypto = Encryptor.from_env() if encryptor is True else (encryptor or None)
        self.root = str(root).rstrip("/")
        self.remote = "://" in self.root and not self.root.startswith("file://")
        if self.remote:
            try:
                import fsspec
            except ImportError as exc:
                raise ImportError('Object-storage artifacts need fsspec (+ s3fs / gcsfs / adlfs): '
                                  'pip install "dataspoof-mlpilot[server]" s3fs') from exc
            self.fs, self.base = fsspec.core.url_to_fs(self.root)
        else:
            self.fs, self.base = None, str(Path(self.root.removeprefix("file://")).resolve())
            Path(self.base).mkdir(parents=True, exist_ok=True)

    def _key(self, *parts) -> str:
        for p in parts:
            if not p or "/" in str(p) or "\\" in str(p) or str(p) in (".", ".."):
                raise ValueError(f"Invalid artifact key part {p!r}")
        return str(PurePosixPath(*map(str, parts)))

    def put(self, blob: bytes, *parts) -> str:
        key = self._key(*parts)
        if self.crypto is not None:
            blob = self.crypto.seal(blob)
        if self.fs is not None:
            path = f"{self.base}/{key}"
            if self.fs.exists(path):
                raise FileExistsError(f"Artifact {key} already exists (artifacts are immutable)")
            with self.fs.open(path, "wb") as fh:
                fh.write(blob)
            return f"{self.root}/{key}"
        local = Path(self.base) / key
        if local.exists():
            raise FileExistsError(f"Artifact {key} already exists (artifacts are immutable)")
        local.parent.mkdir(parents=True, exist_ok=True)
        tmp = local.with_suffix(".partial")
        tmp.write_bytes(blob)
        tmp.replace(local)
        return local.as_uri()

    def delete(self, uri: str) -> None:
        """Remove one object (used for superseded training checkpoints only; everything else is immutable)."""
        if self.fs is not None:
            if not uri.startswith(self.root + "/"):
                raise ValueError("Artifact is outside this store")
            self.fs.rm(f"{self.base}/{uri[len(self.root) + 1:]}")
            return
        from urllib.parse import urlparse
        from urllib.request import url2pathname
        p = Path(url2pathname(urlparse(uri).path)) if uri.startswith("file:") else Path(uri)
        resolved = p.resolve()
        if Path(self.base) not in resolved.parents:
            raise ValueError("Artifact is outside this store")
        resolved.unlink(missing_ok=True)

    def get(self, uri: str) -> bytes:
        data = self._read(uri)
        if data.startswith(MAGIC):
            if self.crypto is None:
                raise ValueError("This artifact is encrypted: set AC_HUB_ENCRYPTION_KEY to read it")
            return self.crypto.open(data)
        return data

    def _read(self, uri: str) -> bytes:
        if self.fs is not None:
            if not uri.startswith(self.root + "/"):
                raise ValueError("Artifact is outside this store")
            with self.fs.open(f"{self.base}/{uri[len(self.root) + 1:]}", "rb") as fh:
                return fh.read()
        from urllib.parse import urlparse
        from urllib.request import url2pathname
        p = Path(url2pathname(urlparse(uri).path)) if uri.startswith("file:") else Path(uri)
        resolved = p.resolve()
        if Path(self.base) not in resolved.parents:
            raise ValueError("Artifact is outside this store")
        return resolved.read_bytes()
