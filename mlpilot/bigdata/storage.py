"""Storage abstraction: one interface over local disks, S3, Azure Blob / ADLS, GCS and HTTP (fsspec),
columnar formats (Parquet, Arrow IPC / Feather, ORC, CSV, NDJSON, Avro) and lake tables (Delta Lake,
Apache Iceberg; Hudi through Spark).

Data is read where it lives: listings and Parquet footers come from storage, row groups stream
straight into workers - nothing is downloaded to the application server first.
"""

from __future__ import annotations

import dataclasses
import hashlib
import re
from pathlib import Path
from typing import Any

TABULAR_EXTS = {".parquet": "parquet", ".pq": "parquet", ".csv": "csv", ".tsv": "csv", ".txt.gz": "csv", ".csv.gz": "csv",
                ".json": "ndjson", ".jsonl": "ndjson", ".ndjson": "ndjson", ".arrow": "ipc", ".feather": "ipc", ".ipc": "ipc",
                ".orc": "orc", ".avro": "avro"}
MEDIA_EXTS = {
    "image": (".jpg", ".jpeg", ".png", ".bmp", ".gif", ".tif", ".tiff", ".webp"),
    "audio": (".wav", ".flac", ".ogg", ".mp3", ".aiff", ".aif", ".m4a"),
    "video": (".mp4", ".avi", ".mov", ".mkv", ".webm", ".m4v"),
    "text": (".txt", ".md", ".html", ".htm", ".pdf", ".docx", ".rst"),
}
CLOUD_PREFIXES = ("s3://", "s3a://", "gs://", "gcs://", "az://", "abfs://", "abfss://", "adl://", "http://", "https://", "hf://")


def is_remote(uri) -> bool:
    return str(uri).lower().startswith(CLOUD_PREFIXES)


def file_format(path: str) -> str | None:
    p = path.lower()
    for ext in sorted(TABULAR_EXTS, key=len, reverse=True):
        if p.endswith(ext):
            return TABULAR_EXTS[ext]
    for kind, exts in MEDIA_EXTS.items():
        if p.endswith(exts):
            return kind
    return None


@dataclasses.dataclass
class FileInfo:
    path: str
    size: int
    format: str | None
    modified: str | None = None      # mtime or ETag: changes when the file does
    partition: dict = dataclasses.field(default_factory=dict)

    @property
    def fingerprint(self) -> str:
        return hashlib.sha1(f"{self.path}|{self.size}|{self.modified}".encode()).hexdigest()[:16]


_HIVE = re.compile(r"(?:^|/)([^/=]+)=([^/]*)")


def hive_partition(path: str) -> dict:
    """``year=2026/month=11/part.parquet`` -> ``{"year": "2026", "month": "11"}``."""
    return {k: v for k, v in _HIVE.findall(path.replace("\\", "/"))}


class Storage:
    """``Storage("s3://bucket/data", key=..., secret=...)`` - list, open, write and delete across back-ends."""

    def __init__(self, uri: str = ".", **storage_options):
        import fsspec
        self.uri = str(uri)
        self.options = storage_options
        if is_remote(self.uri):
            self.fs, self.root = fsspec.core.url_to_fs(self.uri, **storage_options)
        else:
            self.fs = fsspec.filesystem("file")
            self.root = str(Path(self.uri).resolve()) if not any(c in self.uri for c in "*?[") else self.uri
        self.protocol = (self.fs.protocol[0] if isinstance(self.fs.protocol, (list, tuple)) else self.fs.protocol) or "file"

    def _full(self, path: str) -> str:
        if self.protocol in ("file", "local"):
            return path
        return path if "://" in path else f"{self.protocol}://{path}"

    def files(self, pattern: str | None = None, *, recursive: bool = True) -> list:
        """``FileInfo`` for every file under the root (or matching a glob)."""
        target = pattern or self.root
        if any(c in target for c in "*?["):
            found = self.fs.glob(target, detail=True)
            items = found.values() if isinstance(found, dict) else found
        elif self.fs.isdir(target):
            found = self.fs.find(target, detail=True) if recursive else self.fs.ls(target, detail=True)
            items = found.values() if isinstance(found, dict) else found
        else:
            items = [self.fs.info(target)]
        out = []
        for info in items:
            if info.get("type", "file") != "file":
                continue
            name = info["name"]
            if Path(name).name.startswith((".", "_")):      # _SUCCESS, .crc, _delta_log ...
                continue
            mod = info.get("ETag") or info.get("etag") or info.get("mtime") or info.get("LastModified") or info.get("last_modified")
            out.append(FileInfo(self._full(name), int(info.get("size") or 0), file_format(name), str(mod) if mod else None,
                                hive_partition(name)))
        return sorted(out, key=lambda f: f.path)

    def open(self, path: str, mode: str = "rb"):
        return self.fs.open(path, mode)

    def exists(self, path: str) -> bool:
        return self.fs.exists(path)

    def write_bytes(self, path: str, data: bytes):
        with self.fs.open(path, "wb") as fh:
            fh.write(data)

    def read_bytes(self, path: str) -> bytes:
        with self.fs.open(path, "rb") as fh:
            return fh.read()

    def delete(self, path: str):
        self.fs.rm(path)

    def size(self, pattern: str | None = None) -> int:
        return sum(f.size for f in self.files(pattern))


def read_lake_table(uri: str, *, format: str = "delta", version=None, storage_options=None):
    """A lazy Polars frame over a lake table: ``format="delta"`` (``pip install deltalake``) with time travel
    (``version=``), ``"iceberg"`` (``pip install pyiceberg``; a metadata.json path or catalog table) with
    ``version=`` as the snapshot id. Hudi tables: read them with Spark (``SparkExecutor``)."""
    import polars as pl
    if format == "delta":
        try:
            return pl.scan_delta(uri, version=version, storage_options=storage_options)
        except ImportError as exc:
            raise ImportError("Delta Lake tables need: pip install deltalake") from exc
    if format == "iceberg":
        try:
            return pl.scan_iceberg(uri, snapshot_id=version, storage_options=storage_options)
        except ImportError as exc:
            raise ImportError("Iceberg tables need: pip install pyiceberg") from exc
    if format == "hudi":
        raise NotImplementedError("Hudi: read with Spark - SparkExecutor().session.read.format('hudi').load(uri)")
    raise ValueError("format must be delta, iceberg or hudi")


def iter_sql(url: str, query: str, *, chunk_rows: int = 100_000, params: dict | None = None):
    """Stream a large SQL result in chunks (server-side cursor) as Polars frames."""
    import polars as pl
    from sqlalchemy import create_engine, text

    from ..secretstore import resolve
    engine = create_engine(resolve(url))
    with engine.connect().execution_options(stream_results=True) as conn:
        result = conn.execute(text(query), params or {})
        cols = list(result.keys())
        while True:
            rows = result.fetchmany(chunk_rows)
            if not rows:
                break
            yield pl.DataFrame([dict(zip(cols, r)) for r in rows])


def read_avro_batches(path: str, *, batch_rows: int = 50_000, storage_options: Any = None):
    """Avro files as Polars batches (``pip install fastavro``)."""
    try:
        import fastavro   # type: ignore[import-not-found]
    except ImportError as exc:
        raise ImportError("Avro needs: pip install fastavro") from exc
    import fsspec
    import polars as pl
    with fsspec.open(path, "rb", **(storage_options or {})) as fh:
        buf = []
        for rec in fastavro.reader(fh):
            buf.append(rec)
            if len(buf) >= batch_rows:
                yield pl.DataFrame(buf)
                buf = []
        if buf:
            yield pl.DataFrame(buf)
