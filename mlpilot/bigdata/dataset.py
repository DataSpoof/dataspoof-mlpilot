"""``BigDataset``: a dataset as a collection of files, partitions and record batches - never one object in RAM.

>>> ds = mlpilot.bigdata.open("s3://company-data/events/", key=..., secret=...)
>>> ds.summary()                    # files, bytes, formats, modality, partitions, schema
>>> ds.schema_evolution()           # columns added / removed / retyped across files
>>> for batch in ds.batches(columns=["user", "amount"], filter={"country": "IN", "amount": (">", 100)}):
...     ...                         # projection + predicate pushdown, bounded memory
>>> ds.profile()                    # one streaming pass: counts, nulls, min/max, mean/std, ~distinct, top values
>>> ds.to_parquet("s3://lake/events_clean/", partition_by=["country"])   # CSV -> partitioned Parquet, streaming
>>> ds.new_files("state.json")      # incremental ingestion: only new / changed files
"""

from __future__ import annotations

import dataclasses
import hashlib
import heapq
import json
import math
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl

from .memory import AdaptiveBatcher, format_size, parse_size
from .storage import FileInfo, Storage, file_format, is_remote


@dataclasses.dataclass
class Partition:
    """A unit of work: whole files, or row groups of one Parquet file (``row_groups``), or media references."""
    id: str
    files: list
    bytes: int
    row_groups: list | None = None
    rows: int | None = None

    def to_dict(self) -> dict:
        return {"id": self.id, "files": self.files, "bytes": self.bytes, "row_groups": self.row_groups, "rows": self.rows}


def _arrow_format(fmt: str):
    import pyarrow.dataset as pads
    if fmt == "csv":
        return pads.CsvFileFormat()
    if fmt == "ipc":
        return pads.IpcFileFormat()
    if fmt == "orc":
        return pads.OrcFileFormat()
    if fmt == "ndjson":
        return pads.JsonFileFormat()
    return pads.ParquetFileFormat()


def _to_arrow_filter(filt):
    """``{"col": value | [values] | (op, value)}`` -> a pyarrow compute expression (pushed down to the reader)."""
    import pyarrow.compute as pc
    if filt is None:
        return None
    if not isinstance(filt, dict):
        return filt                            # already a pyarrow expression
    expr = None
    ops = {">": lambda f, v: f > v, ">=": lambda f, v: f >= v, "<": lambda f, v: f < v, "<=": lambda f, v: f <= v,
           "==": lambda f, v: f == v, "!=": lambda f, v: f != v}
    for col, cond in filt.items():
        f = pc.field(col)
        if isinstance(cond, tuple) and len(cond) == 2 and cond[0] in ops:
            e = ops[cond[0]](f, cond[1])
        elif isinstance(cond, (list, set)):
            e = f.isin(list(cond))
        else:
            e = f == cond
        expr = e if expr is None else expr & e
    return expr


class BigDataset:
    def __init__(self, files: list, *, storage: Storage | None = None, uri: str | None = None):
        self.files = files
        self.storage = storage
        self.uri = uri
        self._schema: Any = None

    # -- description --------------------------------------------------------
    @property
    def total_bytes(self) -> int:
        return sum(f.size for f in self.files)

    @property
    def formats(self) -> dict:
        return dict(Counter(f.format or "other" for f in self.files).most_common())

    @property
    def modality(self) -> str:
        fmts = Counter(f.format for f in self.files)
        tab = sum(v for k, v in fmts.items() if k in ("parquet", "csv", "ndjson", "ipc", "orc", "avro"))
        media = {k: v for k, v in fmts.items() if k in ("image", "audio", "video", "text")}
        if media and tab:
            return "multimodal"
        if media:
            return max(media, key=lambda k: media[k])
        return "tabular" if tab else "unknown"

    @property
    def storage_options(self) -> dict:
        return self.storage.options if self.storage else {}

    @property
    def tabular_files(self) -> list:
        return [f for f in self.files if f.format in ("parquet", "csv", "ndjson", "ipc", "orc")]

    def fingerprint(self) -> str:
        """Identity of the exact input (paths, sizes, modification stamps)."""
        h = hashlib.sha256()
        for f in self.files:
            h.update(f.fingerprint.encode())
        return h.hexdigest()[:20]

    def summary(self) -> str:
        lines = [f"BigDataset {self.uri or ''}: {len(self.files)} files, {format_size(self.total_bytes)}, modality {self.modality}",
                 f"  formats {self.formats}"]
        parts = {k for f in self.files for k in f.partition}
        if parts:
            lines.append(f"  hive partitions: {sorted(parts)}")
        if self.tabular_files:
            try:
                sch = self.schema()
                lines.append(f"  schema ({len(sch)} columns): " + ", ".join(f"{k}:{v}" for k, v in list(sch.items())[:12]))
                rows = self.count_rows(exact=False)
                if rows is not None:
                    lines.append(f"  rows ~{rows:,}")
            except Exception as exc:   # noqa: BLE001
                lines.append(f"  schema unavailable: {exc}")
        return "\n".join(lines)

    def __repr__(self) -> str:
        return f"BigDataset({len(self.files)} files, {format_size(self.total_bytes)}, {self.modality})"

    # -- schema -------------------------------------------------------------
    def _arrow_dataset(self, files=None, fmt: str | None = None):
        import pyarrow.dataset as pads
        files = files or self.tabular_files
        fmt = fmt or (files[0].format if files else "parquet")
        fs = None
        paths = [f.path if isinstance(f, FileInfo) else f for f in files]
        if self.storage is not None and self.storage.protocol not in ("file", "local"):
            from pyarrow.fs import FSSpecHandler, PyFileSystem
            fs = PyFileSystem(FSSpecHandler(self.storage.fs))
            paths = [p.split("://", 1)[1] if "://" in p else p for p in paths]
        kw: dict = {}
        if fmt == "parquet" and files and all(isinstance(f, FileInfo) for f in files):
            schema = self._unified_arrow_schema(files)
            if schema is not None:
                kw["schema"] = schema       # files written before a column was added yield nulls for it
            base = _partition_base(paths)
            if base is not None:
                import pyarrow as pa
                keys = list(dict.fromkeys(k for f in files for k in f.partition))
                part_schema = pa.schema([(k, pa.string()) for k in keys])
                kw["partitioning"] = pads.partitioning(part_schema, flavor="hive")
                kw["partition_base_dir"] = base
                if schema is not None:
                    kw["schema"] = pa.unify_schemas([schema, part_schema])
        try:
            return pads.dataset(paths, format=_arrow_format(fmt), filesystem=fs, **kw)
        except Exception:  # noqa: BLE001 - incompatible types across files: fall back to the first file's schema
            return pads.dataset(paths, format=_arrow_format(fmt), filesystem=fs)

    def _unified_arrow_schema(self, files, sample: int = 200):
        """Union of the Parquet footers' schemas (permissive type promotion), over up to ``sample`` files."""
        import pyarrow as pa
        import pyarrow.parquet as pq
        key = (len(files), files[0].path, files[-1].path)
        cache = self.__dict__.setdefault("_arrow_schemas", {})
        if key in cache:
            return cache[key]
        pick = files if len(files) <= sample else [files[i] for i in sorted(set(np.linspace(0, len(files) - 1, sample).astype(int)))]
        schemas = []
        for f in pick:
            with (self.storage.open(f.path) if self.storage else open(f.path, "rb")) as fh:
                s = pq.read_schema(fh)
            schemas.append(pa.schema([fld for fld in s if fld.name not in f.partition]).remove_metadata())
        try:
            out = pa.unify_schemas(schemas, promote_options="permissive") if len(schemas) > 1 else schemas[0]
        except (pa.ArrowInvalid, pa.ArrowTypeError, TypeError):
            out = None
        cache[key] = out
        return out

    def file_schema(self, f: FileInfo) -> dict:
        import pyarrow.parquet as pq
        if f.format == "parquet":
            with (self.storage.open(f.path) if self.storage else open(f.path, "rb")) as fh:
                sch = pq.read_schema(fh)
            return {n: str(t) for n, t in zip(sch.names, sch.types)}
        if f.format == "csv":
            df = pl.read_csv(f.path, n_rows=1000, storage_options=self.storage_options or None, infer_schema_length=1000) \
                if is_remote(f.path) else pl.read_csv(f.path, n_rows=1000, infer_schema_length=1000)
            return {k: str(v) for k, v in df.schema.items()}
        sch = self._arrow_dataset([f], f.format).schema
        return {n: str(t) for n, t in zip(sch.names, sch.types)}

    def schema(self, *, sample_files: int = 50) -> dict:
        """The unified schema (union of columns over a sample of files, first type seen)."""
        if self._schema is None:
            merged: dict = {}
            for f in self._sample_files(sample_files):
                for k, v in self.file_schema(f).items():
                    merged.setdefault(k, v)
            for f in self.files:
                for k, v in f.partition.items():
                    merged.setdefault(k, "string (partition)")
            self._schema = merged
        return self._schema

    def _sample_files(self, n: int) -> list:
        tab = self.tabular_files
        if len(tab) <= n:
            return tab
        idx = np.linspace(0, len(tab) - 1, n).astype(int)
        return [tab[i] for i in sorted(set(idx))]

    def schema_evolution(self, *, sample_files: int = 200) -> pl.DataFrame:
        """How the schema changes across files (in path order, which is usually time order)."""
        rows, prev = [], None
        for f in self._sample_files(sample_files):
            sch = self.file_schema(f)
            if prev is not None:
                added = sorted(set(sch) - set(prev))
                removed = sorted(set(prev) - set(sch))
                retyped = sorted(k for k in set(sch) & set(prev) if sch[k] != prev[k])
                if added or removed or retyped:
                    rows.append({"file": f.path, "added": ", ".join(added) or None, "removed": ", ".join(removed) or None,
                                 "retyped": ", ".join(f"{k}: {prev[k]}->{sch[k]}" for k in retyped) or None})
            prev = sch
        return pl.DataFrame(rows, schema={"file": pl.String, "added": pl.String, "removed": pl.String, "retyped": pl.String})

    def count_rows(self, *, exact: bool = True) -> int | None:
        """Row count: Parquet footers (no data read); other formats are scanned when ``exact``."""
        import pyarrow.parquet as pq
        total = 0
        for f in self.tabular_files:
            if f.format == "parquet":
                with (self.storage.open(f.path) if self.storage else open(f.path, "rb")) as fh:
                    total += pq.ParquetFile(fh).metadata.num_rows
            elif exact:
                total += sum(b.height for b in self.batches(files=[f], columns=[]))
            else:
                return None
        return total

    # -- partitions -----------------------------------------------------------
    def partitions(self, target_bytes: Any = "128MB", *, items_per_partition: int | None = None) -> list:
        """Units of work of about ``target_bytes`` each: small files are grouped, big Parquet files are
        split by row groups, media files become reference lists (``items_per_partition``)."""
        import pyarrow.parquet as pq
        target = parse_size(target_bytes)
        parts: list = []
        group: list = []
        size = 0
        media = [f for f in self.files if f.format in ("image", "audio", "video", "text")]
        if media and not self.tabular_files:
            per = items_per_partition or max(1, int(target / max(1, np.median([f.size for f in media]))))
            for i in range(0, len(media), per):
                chunk = media[i:i + per]
                parts.append(Partition(f"p{len(parts):05d}", [f.path for f in chunk], sum(f.size for f in chunk), rows=len(chunk)))
            return parts

        def flush():
            nonlocal group, size
            if group:
                parts.append(Partition(f"p{len(parts):05d}", [f.path for f in group], size))
            group, size = [], 0
        for f in self.tabular_files:
            if f.format == "parquet" and f.size > target * 1.5:
                flush()
                with (self.storage.open(f.path) if self.storage else open(f.path, "rb")) as fh:
                    md = pq.ParquetFile(fh).metadata
                rgs, rg_bytes, rg_rows = [], 0, 0
                for i in range(md.num_row_groups):
                    rg = md.row_group(i)
                    rgs.append(i)
                    rg_bytes += rg.total_byte_size
                    rg_rows += rg.num_rows
                    if rg_bytes >= target:
                        parts.append(Partition(f"p{len(parts):05d}", [f.path], rg_bytes, rgs, rg_rows))
                        rgs, rg_bytes, rg_rows = [], 0, 0
                if rgs:
                    parts.append(Partition(f"p{len(parts):05d}", [f.path], rg_bytes, rgs, rg_rows))
                continue
            if size + f.size > target and group:
                flush()
            group.append(f)
            size += f.size
        flush()
        return parts

    # -- reading ----------------------------------------------------------------
    def read_partition(self, part: Partition, *, columns=None, filter=None) -> pl.DataFrame:
        """One partition as a Polars frame (row groups only, projected and filtered at the reader)."""
        import pyarrow.parquet as pq
        if part.row_groups is not None:
            with (self.storage.open(part.files[0]) if self.storage else open(part.files[0], "rb")) as fh:
                t = pq.ParquetFile(fh).read_row_groups(part.row_groups, columns=columns)
            df = pl.from_arrow(t)
            expr = _to_arrow_filter(filter)
            if expr is not None:
                df = pl.from_arrow(t.filter(expr))
            return df if isinstance(df, pl.DataFrame) else df.to_frame()
        files = [f for f in self.files if f.path in set(part.files)]
        frames = list(self.batches(files=files, columns=columns, filter=filter, batch_rows=10_000_000))
        return pl.concat(frames, how="diagonal_relaxed") if frames else pl.DataFrame()

    def batches(self, *, columns=None, filter=None, batch_rows: int | None = None, memory_budget: Any = "256MB", files=None,
                readahead: int | None = None):
        """Stream Polars record batches with projection (``columns``) and predicate pushdown (``filter``:
        a dict ``{"col": value | [values] | (">", x)}`` or a pyarrow expression). Batch size adapts
        to the measured bytes per row so each batch stays within ``memory_budget``. ``readahead`` bounds how
        many batches the scanner decodes ahead (PyArrow's default is 16; memory-constrained callers pass 1-2)."""
        targets = files or self.tabular_files
        by_fmt: dict = {}
        for f in targets:
            by_fmt.setdefault(f.format, []).append(f)
        batcher = AdaptiveBatcher(target_bytes=parse_size(memory_budget), initial=batch_rows or 65_536)
        expr = _to_arrow_filter(filter)
        for fmt, fs in by_fmt.items():
            if fmt == "avro":
                from .storage import read_avro_batches
                for f in fs:
                    yield from read_avro_batches(f.path, storage_options=self.storage_options)
                continue
            if fmt == "csv":
                for f in fs:
                    yield from self._csv_batches(f, columns, filter, batch_rows)
                continue
            dset = self._arrow_dataset(fs, fmt)
            cols = None if columns is None else [c for c in columns if c in dset.schema.names]
            ra: dict = {}
            if readahead is not None:
                # memory-bounded scan: no pre-buffering of whole column chunks, one decode thread and at most
                # `readahead` batches decoded ahead (210 MB of Arrow buffers -> 34 MB on a 2M-row file)
                import pyarrow.dataset as pads
                ra = {"batch_readahead": max(0, readahead), "fragment_readahead": 1, "use_threads": False}
                if fmt == "parquet":
                    ra["fragment_scan_options"] = pads.ParquetFragmentScanOptions(pre_buffer=False, buffer_size=1 << 20)
            scanner = dset.scanner(columns=cols, filter=expr, batch_size=batch_rows or batcher.size, **ra)
            for rb in scanner.to_batches():
                if rb.num_rows == 0 and columns != []:
                    continue
                df = pl.from_arrow(rb)
                if isinstance(df, pl.Series):
                    df = df.to_frame()
                if columns == []:
                    df = pl.DataFrame({"__n__": pl.Series([None] * rb.num_rows, dtype=pl.Null)})
                batcher.observe(rb.num_rows, rb.nbytes)
                yield df

    def _csv_batches(self, f: FileInfo, columns, filter, batch_rows):
        """Stream one CSV with PyArrow's incremental reader. Column types are inferred once (Polars, first
        10,000 rows) so every block gets the same schema - works on every Polars version and on remote files."""
        import pyarrow as pa
        import pyarrow.csv as pacsv
        so = self.storage_options or None
        head = pl.read_csv(f.path, n_rows=10_000, infer_schema_length=10_000, storage_options=so) if is_remote(f.path) \
            else pl.read_csv(f.path, n_rows=10_000, infer_schema_length=10_000)
        types = {k: pa.from_numpy_dtype(v.to_numpy().dtype) if v.dtype.is_numeric() else pa.large_string()
                 for k, v in head.to_dict().items()}
        types = {k: (pa.bool_() if head[k].dtype == pl.Boolean else t) for k, t in types.items()}
        block = max(1 << 20, int((batch_rows or 65_536) * max(8.0, head.estimated_size() / max(1, head.height))))
        opts = dict(read_options=pacsv.ReadOptions(block_size=block),
                    convert_options=pacsv.ConvertOptions(column_types=types, include_columns=[c for c in (columns or head.columns)
                                                                                              if c in head.columns]))
        fh = self.storage.open(f.path) if self.storage is not None and is_remote(f.path) else open(f.path, "rb")
        try:
            reader = pacsv.open_csv(fh, **opts)
            for rb in reader:
                df = pl.from_arrow(rb)
                df = df if isinstance(df, pl.DataFrame) else df.to_frame()
                if filter is not None:
                    df = _polars_filter(df, filter)
                yield _with_partitions(df, f)
        finally:
            fh.close()

    def scan(self) -> pl.LazyFrame:
        """A lazy Polars frame over every tabular file (for the streaming engine / SQL)."""
        lfs = []
        for f in self.tabular_files:
            so = self.storage_options or None
            if f.format == "parquet":
                lfs.append(pl.scan_parquet(f.path, storage_options=so))
            elif f.format == "csv":
                lfs.append(pl.scan_csv(f.path, storage_options=so))
            elif f.format == "ndjson":
                lfs.append(pl.scan_ndjson(f.path, storage_options=so))
            elif f.format == "ipc":
                lfs.append(pl.scan_ipc(f.path, storage_options=so))
        if not lfs:
            raise ValueError("no tabular files in this dataset")
        return pl.concat(lfs, how="diagonal_relaxed")

    def sql(self, query: str, *, table: str = "data") -> pl.DataFrame:
        """SQL over the dataset with DuckDB's out-of-core engine when installed, else Polars' streaming SQL."""
        try:
            import duckdb
            con = duckdb.connect()
            paths = [f.path for f in self.tabular_files]
            fmt = self.tabular_files[0].format if self.tabular_files else "parquet"
            reader = {"parquet": "read_parquet", "csv": "read_csv_auto", "ndjson": "read_json_auto"}.get(fmt)
            if reader and not is_remote(paths[0]):
                con.execute(f"CREATE VIEW {table} AS SELECT * FROM {reader}({paths!r}, union_by_name=true)")
                res = con.sql(query) if hasattr(con, "sql") else con.execute(query)
                fetch = next(getattr(res, m) for m in ("to_arrow_table", "fetch_arrow_table", "arrow") if hasattr(res, m))
                out = pl.from_arrow(fetch())
                return out if isinstance(out, pl.DataFrame) else out.to_frame()
        except ImportError:
            pass
        ctx = pl.SQLContext({table: self.scan()})
        return ctx.execute(query).collect(engine="streaming")

    def sample(self, n: int = 10_000, *, seed: int = 0, columns=None) -> pl.DataFrame:
        """A uniform random sample of ``n`` rows in one streaming pass (reservoir over batches)."""
        rng = np.random.default_rng(seed)
        reservoir: pl.DataFrame | None = None
        seen = 0
        for b in self.batches(columns=columns):
            keys = rng.random(b.height)
            b = b.with_columns(pl.Series("__k__", keys))
            seen += b.height
            reservoir = b if reservoir is None else pl.concat([reservoir, b], how="diagonal_relaxed")
            if reservoir.height > n:
                reservoir = reservoir.top_k(n, by="__k__")
        return reservoir.drop("__k__") if reservoir is not None else pl.DataFrame()

    # -- profiling ----------------------------------------------------------------
    def profile(self, *, columns=None, top: int = 5, sketch_k: int = 1024) -> pl.DataFrame:
        """One streaming pass of per-column statistics, mergeable across workers:
        count, nulls, min, max, mean, std (Welford / Chan), approximate distinct (KMV sketch) and top values
        (space-saving)."""
        stats: dict = {}
        for b in self.batches(columns=columns):
            for name in b.columns:
                stats.setdefault(name, ColumnSketch(name, k=sketch_k)).update(b[name])
        return pl.DataFrame([s.result(top) for s in stats.values()])

    # -- writing ------------------------------------------------------------------
    def to_parquet(self, output: str, *, partition_by=None, rows_per_file: int = 1_000_000, compression: str = "zstd",
                   columns=None, filter=None, transform=None, storage_options=None) -> dict:
        """Rewrite into (hive-partitioned) Parquet, streaming batch by batch. ``transform``: an optional
        ``DataFrame -> DataFrame`` function (or fitted MLPilot pipeline) applied to every batch."""
        import pyarrow as pa
        import pyarrow.dataset as pads
        rows = 0

        def gen():
            nonlocal rows
            for b in self.batches(columns=columns, filter=filter):
                if transform is not None:
                    b = transform.transform(b) if hasattr(transform, "transform") else transform(b)
                rows += b.height
                yield b.to_arrow()
        it = gen()
        first = next(it, None)
        if first is None:
            return {"rows": 0, "output": output}
        schema = first.schema

        def batches():
            for t in [first, *it]:
                t = t.cast(schema) if t.schema != schema else t
                yield from t.to_batches()
        fs = None
        target = output
        if is_remote(output):
            import fsspec
            from pyarrow.fs import FSSpecHandler, PyFileSystem
            ffs, target = fsspec.core.url_to_fs(output, **(storage_options or self.storage_options))
            fs = PyFileSystem(FSSpecHandler(ffs))
        else:
            Path(output).mkdir(parents=True, exist_ok=True)
        pads.write_dataset(pa.RecordBatchReader.from_batches(schema, batches()), target, filesystem=fs, format="parquet",
                           partitioning=list(partition_by) if partition_by else None, partitioning_flavor="hive" if partition_by else None,
                           max_rows_per_file=rows_per_file, max_rows_per_group=min(rows_per_file, 128 * 1024),
                           existing_data_behavior="overwrite_or_ignore",
                           file_options=pads.ParquetFileFormat().make_write_options(compression=compression))
        return {"rows": rows, "output": output}

    # -- incremental ------------------------------------------------------------------
    def new_files(self, state_file) -> list:
        """Files that are new or changed since ``commit_files(state_file)`` was last called."""
        p = Path(state_file)
        seen = json.loads(p.read_text(encoding="utf-8")) if p.exists() else {}
        return [f for f in self.files if seen.get(f.path) != f.fingerprint]

    def commit_files(self, state_file, files=None):
        p = Path(state_file)
        seen = json.loads(p.read_text(encoding="utf-8")) if p.exists() else {}
        for f in files or self.files:
            seen[f.path] = f.fingerprint
        tmp = p.with_suffix(".tmp")
        tmp.write_text(json.dumps(seen, indent=1), encoding="utf-8")
        tmp.replace(p)

    def subset(self, files) -> "BigDataset":
        keep = {f.path if isinstance(f, FileInfo) else f for f in files}
        return BigDataset([f for f in self.files if f.path in keep], storage=self.storage, uri=self.uri)


def _partition_base(paths) -> str | None:
    """The directory above the first ``key=value`` segment, when every path shares it (hive layout)."""
    bases = set()
    for p in paths:
        parts = p.replace("\\", "/").split("/")
        idx = next((i for i, s in enumerate(parts[:-1]) if "=" in s), None)
        if idx is None:
            return None
        bases.add("/".join(parts[:idx]))
    return bases.pop() if len(bases) == 1 else None


def _with_partitions(df: pl.DataFrame, f: FileInfo) -> pl.DataFrame:
    if f.partition:
        df = df.with_columns([pl.lit(v).alias(k) for k, v in f.partition.items() if k not in df.columns])
    return df


def _polars_filter(df: pl.DataFrame, filt) -> pl.DataFrame:
    if not isinstance(filt, dict):
        return df
    expr = None
    for col, cond in filt.items():
        if col not in df.columns:
            continue
        c = pl.col(col)
        if isinstance(cond, tuple) and len(cond) == 2:
            op, v = cond
            e = {">": c > v, ">=": c >= v, "<": c < v, "<=": c <= v, "==": c == v, "!=": c != v}[op]
        elif isinstance(cond, (list, set)):
            e = c.is_in(list(cond))
        else:
            e = c == cond
        expr = e if expr is None else expr & e
    return df.filter(expr) if expr is not None else df


def _lazy_batches(lf: pl.LazyFrame, columns, filt, batch_rows: int):
    if filt is not None and isinstance(filt, dict):
        for col, cond in filt.items():
            if isinstance(cond, tuple):
                op, v = cond
                c = pl.col(col)
                lf = lf.filter({">": c > v, ">=": c >= v, "<": c < v, "<=": c <= v, "==": c == v, "!=": c != v}[op])
            elif isinstance(cond, (list, set)):
                lf = lf.filter(pl.col(col).is_in(list(cond)))
            else:
                lf = lf.filter(pl.col(col) == cond)
    if columns is not None:
        lf = lf.select(columns)
    offset = 0
    while True:
        df = lf.slice(offset, batch_rows).collect()
        if df.height == 0:
            break
        yield df
        offset += batch_rows


class ColumnSketch:
    """Mergeable streaming statistics for one column."""

    def __init__(self, name: str, k: int = 1024, top_capacity: int = 64):
        self.name, self.k, self.capacity = name, k, top_capacity
        self.count = self.nulls = 0
        self.n = 0
        self.mean = 0.0
        self.m2 = 0.0
        self.min: Any = None
        self.max: Any = None
        self.dtype: str | None = None
        self._kmv: list = []           # max-heap (negated) of the k smallest hashes
        self._kmv_set: set = set()
        self.top: dict = {}

    def update(self, s: pl.Series):
        self.dtype = self.dtype or str(s.dtype)
        self.count += s.len()
        self.nulls += s.null_count()
        v = s.drop_nulls()
        if not v.len():
            return
        if v.dtype.is_numeric():
            arr = v.cast(pl.Float64).to_numpy()
            nb, mb = len(arr), float(arr.mean())
            m2b = float(((arr - mb) ** 2).sum())
            delta = mb - self.mean
            tot = self.n + nb
            self.mean += delta * nb / tot
            self.m2 += m2b + delta * delta * self.n * nb / tot
            self.n = tot
        try:
            lo, hi = v.min(), v.max()
            self.min = lo if self.min is None else min(self.min, lo)
            self.max = hi if self.max is None else max(self.max, hi)
        except TypeError:
            pass
        for h in v.hash(seed=0).to_numpy():
            h = int(h)
            if h in self._kmv_set:
                continue
            if len(self._kmv) < self.k:
                heapq.heappush(self._kmv, -h)
                self._kmv_set.add(h)
            elif h < -self._kmv[0]:
                out = -heapq.heappushpop(self._kmv, -h)
                self._kmv_set.discard(out)
                self._kmv_set.add(h)
        low_card_int = v.dtype.is_integer() and v.n_unique() <= max(100, v.len() // 100)
        if v.dtype in (pl.String, pl.Categorical, pl.Enum, pl.Boolean) or low_card_int:
            for val, cnt in v.value_counts(sort=True).head(self.capacity).iter_rows():
                self._space_saving(val, cnt)

    def _space_saving(self, val, cnt):
        if val in self.top:
            self.top[val] += cnt
        elif len(self.top) < self.capacity:
            self.top[val] = cnt
        else:
            low = min(self.top, key=lambda k: self.top[k])
            base = self.top.pop(low)
            self.top[val] = base + cnt

    def merge(self, other: "ColumnSketch") -> "ColumnSketch":
        self.count += other.count
        self.nulls += other.nulls
        if other.n:
            delta = other.mean - self.mean
            tot = self.n + other.n
            self.mean += delta * other.n / tot
            self.m2 += other.m2 + delta * delta * self.n * other.n / tot
            self.n = tot
        for attr, fn in (("min", min), ("max", max)):
            a, b = getattr(self, attr), getattr(other, attr)
            setattr(self, attr, b if a is None else (a if b is None else fn(a, b)))
        for h in other._kmv_set:
            if h not in self._kmv_set:
                if len(self._kmv) < self.k:
                    heapq.heappush(self._kmv, -h)
                    self._kmv_set.add(h)
                elif h < -self._kmv[0]:
                    out = -heapq.heappushpop(self._kmv, -h)
                    self._kmv_set.discard(out)
                    self._kmv_set.add(h)
        for val, cnt in other.top.items():
            self._space_saving(val, cnt)
        return self

    def distinct(self) -> int:
        if len(self._kmv) < self.k:
            return len(self._kmv)
        kth = -self._kmv[0] / 2 ** 64
        return int((self.k - 1) / kth) if kth > 0 else len(self._kmv)

    def result(self, top: int = 5) -> dict:
        std = math.sqrt(self.m2 / (self.n - 1)) if self.n > 1 else None
        return {"column": self.name, "dtype": self.dtype, "count": self.count, "nulls": self.nulls,
                "null_pct": round(100 * self.nulls / max(1, self.count), 3),
                "min": None if self.min is None else str(self.min), "max": None if self.max is None else str(self.max),
                "mean": round(self.mean, 6) if self.n else None, "std": round(std, 6) if std is not None else None,
                "approx_distinct": self.distinct(),
                "top_values": ", ".join(f"{k} ({v})" for k, v in sorted(self.top.items(), key=lambda kv: -kv[1])[:top]) or None}


def open_dataset(uri, *, pattern: str | None = None, recursive: bool = True, **storage_options) -> BigDataset:
    """A ``BigDataset`` over a folder, glob or bucket prefix (``s3://``, ``gs://``, ``az://``, ``abfss://``)."""
    st = Storage(str(uri), **storage_options)
    files = st.files(pattern, recursive=recursive)
    if not files:
        raise FileNotFoundError(f"no files found at {uri}")
    return BigDataset(files, storage=st, uri=str(uri))


__all__ = ["BigDataset", "Partition", "ColumnSketch", "open_dataset", "file_format"]
