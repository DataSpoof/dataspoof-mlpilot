"""One view over every input the engine accepts: a file, folder, glob or bucket prefix (Parquet, CSV, NDJSON,
Arrow IPC), a :class:`~mlpilot.bigdata.BigDataset`, or an in-memory Polars / pandas frame.

What it adds for planning: Parquet footers read without touching data (rows, row groups, per-column
uncompressed bytes, null counts, min / max), block sampling (random row groups instead of a full pass) and
a DuckDB table expression for out-of-core SQL.
"""

from __future__ import annotations

import dataclasses
from typing import Any

import numpy as np
import polars as pl

from ..bigdata.dataset import BigDataset, _polars_filter, open_dataset
from ..bigdata.storage import is_remote

__all__ = ["ColumnMeta", "Source", "as_source"]


@dataclasses.dataclass
class ColumnMeta:
    name: str
    dtype: str
    uncompressed_bytes: int | None = None
    compressed_bytes: int | None = None
    null_count: int | None = None
    min: Any = None
    max: Any = None


class Source:
    def __init__(self, dataset: BigDataset | None = None, frame: pl.DataFrame | None = None, uri: str | None = None):
        self.dataset, self.frame, self.uri = dataset, frame, uri
        self._meta: dict | None = None
        self._schema: dict | None = None

    # -- description ------------------------------------------------------------------------------
    @property
    def in_memory(self) -> bool:
        return self.frame is not None

    @property
    def files(self) -> list:
        return [] if self.dataset is None else self.dataset.tabular_files

    @property
    def format(self) -> str:
        if self.frame is not None:
            return "memory"
        fmts = {f.format for f in self.files}
        return fmts.pop() if len(fmts) == 1 else "mixed"

    @property
    def disk_bytes(self) -> int:
        return int(self.frame.estimated_size()) if self.frame is not None else sum(f.size for f in self.files)

    @property
    def remote(self) -> bool:
        return any(is_remote(f.path) for f in self.files)

    def fingerprint(self) -> str:
        if self.frame is not None:
            import hashlib
            h = hashlib.sha256(str(self.frame.schema).encode())
            h.update(str(self.frame.height).encode())
            h.update(self.frame.head(1000).hash_rows(seed=0).to_numpy().tobytes())
            return h.hexdigest()[:20]
        return self.dataset.fingerprint()

    def schema(self) -> dict:
        """Column -> Polars dtype (first file / the frame)."""
        if self._schema is None:
            if self.frame is not None:
                self._schema = dict(self.frame.schema)
            elif self.format == "parquet":          # the footer is enough: no data page is decoded
                import pyarrow.parquet as pq
                with self._open(self.files[0].path) as fh:
                    self._schema = dict(pl.from_arrow(pq.ParquetFile(fh).schema_arrow.empty_table()).schema)
            else:
                first = next(self.batches(batch_rows=1_000, files=self.files[:1]), None)
                self._schema = {} if first is None else dict(first.schema)
        return self._schema

    def _open(self, path):
        st = self.dataset.storage if self.dataset is not None else None
        return st.open(path) if st is not None and is_remote(path) else open(path, "rb")

    def parquet_meta(self) -> dict | None:
        """Footer metadata of every Parquet file (no data pages read): rows, row groups and per-column bytes,
        nulls and min / max from the column statistics."""
        if self._meta is not None or self.format != "parquet":
            return self._meta
        import pyarrow.parquet as pq
        rows, groups = 0, []
        cols: dict = {}
        for f in self.files:
            with self._open(f.path) as fh:
                md = pq.ParquetFile(fh).metadata
            rows += md.num_rows
            for g in range(md.num_row_groups):
                rg = md.row_group(g)
                groups.append((f.path, g, rg.num_rows, rg.total_byte_size))
                for c in range(rg.num_columns):
                    cc = rg.column(c)
                    name = cc.path_in_schema
                    m = cols.setdefault(name, ColumnMeta(name, str(cc.physical_type), 0, 0, 0))
                    m.uncompressed_bytes += cc.total_uncompressed_size
                    m.compressed_bytes += cc.total_compressed_size
                    st = cc.statistics
                    if st is not None and st.has_null_count and m.null_count is not None:
                        m.null_count += st.null_count
                    else:
                        m.null_count = None
                    if st is not None and st.has_min_max:
                        try:
                            m.min = st.min if m.min is None else min(m.min, st.min)
                            m.max = st.max if m.max is None else max(m.max, st.max)
                        except TypeError:
                            pass
        self._meta = {"rows": rows, "row_groups": groups, "columns": cols}
        return self._meta

    def count_rows(self, *, exact: bool = False) -> int | None:
        if self.frame is not None:
            return self.frame.height
        meta = self.parquet_meta()
        if meta is not None:
            return meta["rows"]
        return self.dataset.count_rows(exact=True) if exact else None

    # -- reading ------------------------------------------------------------------------------------
    def batches(self, *, columns=None, filter=None, batch_rows: int = 65_536, files=None):
        """Record batches of at most ``batch_rows`` rows, projected to ``columns`` and filtered at the reader."""
        if self.frame is not None:
            df = self.frame if columns is None else self.frame.select([c for c in columns if c in self.frame.columns])
            df = _polars_filter(df, filter) if filter is not None else df
            for off in range(0, df.height, batch_rows):
                yield df.slice(off, batch_rows)
            return
        for b in self.dataset.batches(columns=columns, filter=filter, batch_rows=batch_rows, files=files, readahead=0):
            if b.height > batch_rows * 1.5:          # CSV blocks can exceed the request: split them
                for off in range(0, b.height, batch_rows):
                    yield b.slice(off, batch_rows)
            else:
                yield b

    def block_sample(self, n: int = 100_000, *, seed: int = 0, columns=None, filter=None) -> pl.DataFrame:
        """About ``n`` rows read from randomly chosen row groups (Parquet) or files (other formats), not a
        full pass. In-memory frames are sampled row-wise. CSV without row groups is sampled by whole files,
        so a single big CSV gives its first rows: convert it to Parquet for random blocks."""
        rng = np.random.default_rng(seed)
        if self.frame is not None:
            df = _polars_filter(self.frame, filter) if filter is not None else self.frame
            df = df if columns is None else df.select([c for c in columns if c in df.columns])
            return df if df.height <= n else df.sample(n, seed=seed)
        meta = self.parquet_meta()
        if meta is not None and meta["row_groups"]:
            import pyarrow.parquet as pq
            groups = list(meta["row_groups"])
            order = rng.permutation(len(groups))
            frames, got = [], 0
            for i in order:
                path, g, _, _ = groups[i]
                with self._open(path) as fh:
                    t = pq.ParquetFile(fh).read_row_group(g, columns=columns)
                arrow_df = pl.from_arrow(t)
                df = arrow_df if isinstance(arrow_df, pl.DataFrame) else arrow_df.to_frame()
                if filter is not None:
                    df = _polars_filter(df, filter)
                frames.append(df)
                got += df.height
                if got >= n * 1.2:
                    break
            out = pl.concat(frames, how="diagonal_relaxed") if frames else pl.DataFrame()
            return out if out.height <= n else out.sample(n, seed=seed)
        files = list(self.files)
        frames, got = [], 0
        for i in rng.permutation(len(files)):
            for b in self.dataset.batches(columns=columns, filter=filter, batch_rows=min(n, 65_536), files=[files[i]]):
                frames.append(b)
                got += b.height
                if got >= n:
                    break
            if got >= n:
                break
        out = pl.concat(frames, how="diagonal_relaxed") if frames else pl.DataFrame()
        return out if out.height <= n else out.sample(n, seed=seed)

    def partitions(self, target_bytes="128MB") -> list:
        if self.frame is not None:
            raise ValueError("in-memory frames have no file partitions")
        return self.dataset.partitions(target_bytes)

    def duckdb_table(self) -> str:
        """A DuckDB table expression over the files (``read_parquet([...])`` / ``read_csv_auto``)."""
        if self.frame is not None:
            raise ValueError("in-memory frames are queried with Polars")
        paths = [f.path.replace("\\", "/") for f in self.files]
        reader = {"parquet": "read_parquet", "csv": "read_csv_auto", "ndjson": "read_json_auto"}.get(self.format)
        if reader is None:
            raise ValueError(f"DuckDB can't read format {self.format!r}")
        return f"{reader}({paths!r}, union_by_name=true)"


def as_source(data, **storage_options) -> Source:
    if isinstance(data, Source):
        return data
    if isinstance(data, BigDataset):
        return Source(dataset=data, uri=data.uri)
    if isinstance(data, pl.LazyFrame):
        data = data.collect(engine="streaming")
    if isinstance(data, pl.DataFrame):
        return Source(frame=data)
    try:
        import pandas as pd
        if isinstance(data, pd.DataFrame):
            return Source(frame=pl.from_pandas(data))
    except ImportError:      # pragma: no cover
        pass
    return Source(dataset=open_dataset(str(data), **storage_options), uri=str(data))
