"""Data profiler: what a dataset contains, learned at the cheapest level that answers the question.

Three levels, each a superset of the one before:

* ``metadata`` - file footers only (no data pages): rows, bytes on disk and in memory, column types, nulls and
  min / max from Parquet statistics. Seconds for 100 GB.
* ``sample`` (default) - plus a block sample (random row groups): null rates, cardinality in the sample,
  quantiles, top values, column roles. Reads ~100,000 rows whatever the size.
* ``full`` - plus one streaming pass with mergeable sketches: exact counts and nulls, HyperLogLog distinct
  counts, KLL quantiles, top values, duplicate rows (Bloom filter) and the exact target distribution.
  Fixed memory per column; partitions can be profiled on several workers and merged.

The profile also decides each column's *role* (numeric, categorical, high-cardinality, datetime, boolean,
identifier, constant, mostly-null, free text), which is how columns get pruned before any heavy work.
"""

from __future__ import annotations

import dataclasses
import math
import time
from typing import Any

import numpy as np
import polars as pl

from ..bigdata.memory import format_size
from .sketches import BloomFilter, HyperLogLog, KLLQuantiles, hash_rows, hash_series
from .source import Source, as_source

__all__ = ["QUANTILES", "ColumnProfile", "ColumnStats", "DataProfile", "profile_data"]

QUANTILES = (0.0, 0.01, 0.05, 0.25, 0.5, 0.75, 0.95, 0.99, 1.0)
_ID_HINTS = ("id", "uuid", "guid", "key", "hash", "number", "no")


def _kind(dtype) -> str:
    if dtype == pl.Boolean:
        return "boolean"
    if dtype.is_numeric():
        return "numeric"
    if dtype.is_temporal():
        return "datetime"
    if dtype in (pl.String, pl.Categorical, pl.Enum):
        return "string"
    return "other"


class ColumnStats:
    """Mergeable one-pass statistics for one column (fixed memory: an HLL, a KLL and up to ``top_capacity``
    value counts)."""

    def __init__(self, name: str, kind: str, *, hll_p: int = 12, kll_k: int = 200, top_capacity: int = 256):
        self.name, self.kind, self.top_capacity = name, kind, top_capacity
        self.count = self.nulls = 0
        self.n = 0
        self.mean = self.m2 = 0.0
        self.min: Any = None
        self.max: Any = None
        self.len_sum = 0
        self.hll = HyperLogLog(hll_p)
        self.kll = KLLQuantiles(kll_k) if kind in ("numeric", "datetime", "boolean") else None
        self.top: dict = {}

    def update(self, s: pl.Series):
        self.count += s.len()
        self.nulls += s.null_count()
        v = s.drop_nulls()
        if not v.len():
            return
        if self.kind == "numeric":
            v = v.filter(v.is_finite()) if v.dtype.is_float() else v
        self.hll.update(hash_series(v))
        if self.kll is not None:
            arr = v.cast(pl.Int64).cast(pl.Float64).to_numpy() if self.kind == "datetime" else v.cast(pl.Float64).to_numpy()
            if arr.size:
                nb, mb = arr.size, float(arr.mean())
                m2b = float(((arr - mb) ** 2).sum())
                tot = self.n + nb
                d = mb - self.mean
                self.mean += d * nb / tot
                self.m2 += m2b + d * d * self.n * nb / tot
                self.n = tot
                self.kll.update(arr)
        try:
            lo, hi = v.min(), v.max()
            self.min = lo if self.min is None else min(self.min, lo)
            self.max = hi if self.max is None else max(self.max, hi)
        except TypeError:
            pass
        if self.kind == "string":
            self.len_sum += int(v.str.len_chars().sum() or 0)
        if self.kind in ("string", "boolean") or (self.kind == "numeric" and v.dtype.is_integer()):
            vc = v.value_counts(sort=True).head(self.top_capacity)
            for val, cnt in vc.iter_rows():
                self._add_top(val, int(cnt))

    def _add_top(self, val, cnt):
        if val in self.top:
            self.top[val] += cnt
        elif len(self.top) < self.top_capacity:
            self.top[val] = cnt
        else:                                   # space-saving: replace the smallest counter
            low = min(self.top, key=self.top.__getitem__)
            self.top[val] = self.top.pop(low) + cnt

    def merge(self, o: ColumnStats) -> ColumnStats:
        self.count += o.count
        self.nulls += o.nulls
        if o.n:
            tot = self.n + o.n
            d = o.mean - self.mean
            self.mean += d * o.n / tot
            self.m2 += o.m2 + d * d * self.n * o.n / tot
            self.n = tot
        for attr, fn in (("min", min), ("max", max)):
            a, b = getattr(self, attr), getattr(o, attr)
            try:
                setattr(self, attr, b if a is None else (a if b is None else fn(a, b)))
            except TypeError:
                pass
        self.len_sum += o.len_sum
        self.hll.merge(o.hll)
        if self.kll is not None and o.kll is not None:
            self.kll.merge(o.kll)
        for val, cnt in o.top.items():
            self._add_top(val, cnt)
        return self

    @property
    def memory_bytes(self) -> int:
        return self.hll.memory_bytes + (self.kll.memory_bytes if self.kll else 0) + 64 * len(self.top)


@dataclasses.dataclass
class ColumnProfile:
    name: str
    dtype: str
    kind: str
    role: str = "unknown"
    reason: str = ""
    null_frac: float = 0.0
    distinct: float | None = None
    distinct_method: str = "sample"         # sample (lower bound) | hll | exact
    seen: int = 0                            # non-null values the distinct count was measured over
    mean: float | None = None
    std: float | None = None
    min: Any = None
    max: Any = None
    quantiles: dict = dataclasses.field(default_factory=dict)
    top: list = dataclasses.field(default_factory=list)
    avg_length: float | None = None
    memory_bytes: int | None = None

    @property
    def median(self) -> float | None:
        return self.quantiles.get(0.5)

    def to_dict(self) -> dict:
        d = dataclasses.asdict(self)
        d["quantiles"] = {str(k): v for k, v in self.quantiles.items()}
        d["min"], d["max"] = (None if self.min is None else str(self.min)), (None if self.max is None else str(self.max))
        d["top"] = [[str(k), int(c)] for k, c in self.top[:10]]
        return d


@dataclasses.dataclass
class DataProfile:
    level: str
    format: str
    disk_bytes: int
    rows: int | None
    rows_exact: bool
    in_memory_bytes: int | None
    columns: dict
    target: str | None = None
    task: str | None = None
    classes: list | None = None
    class_counts: dict | None = None
    duplicates: int | None = None
    duplicates_method: str | None = None
    sample_rows: int = 0
    seconds: float = 0.0
    sketch_memory_bytes: int = 0
    notes: list = dataclasses.field(default_factory=list)

    @property
    def bytes_per_row(self) -> float:
        return (self.in_memory_bytes or 0) / max(1, self.rows or 1)

    def features(self) -> list:
        return [c.name for c in self.columns.values() if c.role in ("numeric", "boolean", "categorical", "high_cardinality",
                                                                     "datetime")]

    def pruned(self) -> dict:
        return {c.name: c.reason for c in self.columns.values() if c.role in ("identifier", "constant", "mostly_null", "text",
                                                                               "unsupported")}

    @property
    def positive_rate(self) -> float | None:
        if not self.class_counts or len(self.class_counts) != 2:
            return None
        tot = sum(self.class_counts.values())
        return min(self.class_counts.values()) / max(1, tot)

    def summary(self) -> str:
        rows = f"{self.rows:,}" if self.rows is not None else "unknown"
        lines = [f"Data profile ({self.level}, {self.seconds:.1f}s): {rows} rows{'' if self.rows_exact else ' (estimated)'}, "
                 f"{format_size(self.disk_bytes)} on disk ({self.format}), ~{format_size(self.in_memory_bytes or 0)} in memory",
                 f"  {len(self.columns)} columns -> {len(self.features())} features; pruned: "
                 + (", ".join(f"{k} ({v})" for k, v in self.pruned().items()) or "none")]
        if self.task:
            extra = f", positive rate {self.positive_rate:.4f}" if self.positive_rate is not None else ""
            lines.append(f"  target {self.target!r}: {self.task}"
                         + (f", {len(self.classes)} classes" if self.classes else "") + extra)
        if self.duplicates is not None:
            lines.append(f"  duplicate rows: {self.duplicates:,} ({self.duplicates_method})")
        for c in self.columns.values():
            d = "?" if c.distinct is None else f"{c.distinct:,.0f}{'+' if c.distinct_method == 'sample' else ''}"
            lines.append(f"    {c.name:<24} {c.kind:<9} {c.role:<17} nulls {100 * c.null_frac:5.1f}%  distinct {d}")
        lines += [f"  note: {n}" for n in self.notes]
        return "\n".join(lines)

    def to_dict(self) -> dict:
        d = {k: v for k, v in dataclasses.asdict(self).items() if k != "columns"}
        d["columns"] = {k: c.to_dict() for k, c in self.columns.items()}
        d["classes"] = None if self.classes is None else [str(c) for c in self.classes]
        d["class_counts"] = None if self.class_counts is None else {str(k): int(v) for k, v in self.class_counts.items()}
        d["features"], d["pruned"] = self.features(), self.pruned()
        return d


# --------------------------------------------------------------------------------------------- helpers
def _sample_column(name: str, s: pl.Series, n_total: int | None) -> ColumnProfile:
    kind = _kind(s.dtype)
    cp = ColumnProfile(name=name, dtype=str(s.dtype), kind=kind)
    cp.null_frac = s.null_count() / max(1, s.len())
    v = s.drop_nulls()
    if kind == "numeric" and v.dtype.is_float():
        v = v.filter(v.is_finite())
    cp.distinct = float(v.n_unique()) if v.len() else 0.0
    cp.seen = int(v.len())
    if v.len():
        if kind in ("numeric", "boolean", "datetime"):
            arr = (v.cast(pl.Int64) if kind == "datetime" else v).cast(pl.Float64).to_numpy()
            cp.mean, cp.std = float(arr.mean()), float(arr.std(ddof=1)) if arr.size > 1 else 0.0
            cp.quantiles = {q: float(x) for q, x in zip(QUANTILES, np.quantile(arr, QUANTILES))}
        try:
            cp.min, cp.max = v.min(), v.max()
        except TypeError:
            pass
        if kind == "string":
            cp.avg_length = float(v.str.len_chars().mean() or 0)  # type: ignore[arg-type]
        if kind in ("string", "boolean") or (kind == "numeric" and v.dtype.is_integer()):
            cp.top = [(k, int(c)) for k, c in v.value_counts(sort=True).head(64).iter_rows()]
    if n_total and v.len() and cp.distinct >= 0.95 * v.len():
        cp.distinct_method = "sample"       # every sampled value distinct: the real count is at least this
    return cp


def _from_stats(st: ColumnStats, dtype: str) -> ColumnProfile:
    cp = ColumnProfile(name=st.name, dtype=dtype, kind=st.kind)
    cp.null_frac = st.nulls / max(1, st.count)
    cp.distinct, cp.distinct_method = st.hll.estimate(), "hll"
    cp.seen = st.count - st.nulls
    if st.n:
        cp.mean = st.mean
        cp.std = math.sqrt(st.m2 / (st.n - 1)) if st.n > 1 else 0.0
    if st.kll is not None and st.kll.count:
        cp.quantiles = dict(zip(QUANTILES, st.kll.quantiles(QUANTILES)))
    cp.min, cp.max = st.min, st.max
    if st.kind == "string":
        cp.avg_length = st.len_sum / max(1, st.count - st.nulls)
    cp.top = sorted(st.top.items(), key=lambda kv: -kv[1])[:64]
    return cp


def _assign_roles(cols: dict, target: str | None, rows: int | None, *, onehot_max: int = 32):
    n = rows or 0
    for c in cols.values():
        lname = c.name.lower()
        tokens = set(lname.replace("-", "_").split("_"))
        unique_ratio = (c.distinct or 0) / max(1, c.seen) if c.seen else 0.0
        big = c.seen > 1000 or n > 1000
        if c.name == target:
            c.role, c.reason = "target", "target"
        elif c.null_frac > 0.95:
            c.role, c.reason = "mostly_null", f"{100 * c.null_frac:.0f}% null"
        elif c.distinct is not None and c.distinct <= 1:
            c.role, c.reason = "constant", "a single value"
        elif c.kind == "boolean":
            c.role = "boolean"
        elif c.kind == "datetime":
            c.role = "datetime"
        elif c.kind == "numeric":
            integer = "int" in c.dtype.lower()
            if integer and unique_ratio > 0.95 and big and (tokens & set(_ID_HINTS) or lname.endswith("id")):
                c.role, c.reason = "identifier", "an integer key (a distinct value per row)"
            else:
                c.role = "numeric"
        elif c.kind == "string":
            if (c.avg_length or 0) > 40 and (c.distinct or 0) > onehot_max:
                c.role, c.reason = "text", "free text (use mlpilot.text for embeddings)"
            elif unique_ratio > 0.95 and big:
                c.role, c.reason = "identifier", "a distinct value per row"
            elif (c.distinct or 0) <= onehot_max:
                c.role = "categorical"
            else:
                c.role = "high_cardinality"
        else:
            c.role, c.reason = "unsupported", f"type {c.dtype}"


def _target_task(cp: ColumnProfile, task: str) -> str:
    if task != "auto":
        return task
    if cp.kind in ("string", "boolean"):
        return "classification"
    if cp.kind == "numeric" and cp.distinct is not None and cp.distinct <= 20 and "int" in cp.dtype.lower():
        return "classification"
    if cp.kind == "numeric" and cp.distinct is not None and cp.distinct <= 2:
        return "classification"
    return "regression"


def target_distribution(src: Source, target: str, *, filter=None, memory_limit: str | None = None,
                        temp_dir: str | None = None) -> dict:
    """Exact value counts of one column: DuckDB out-of-core group-by over files (only the target column is
    read), a Polars group-by for in-memory frames."""
    if src.in_memory or filter is not None or src.remote:
        df = src.frame if src.in_memory else None
        if df is None:
            counts: dict = {}
            for b in src.batches(columns=[target], filter=filter, batch_rows=1_000_000):
                for k, v in b[target].drop_nulls().value_counts().iter_rows():
                    counts[k] = counts.get(k, 0) + int(v)
            return counts
        if filter is not None:
            from ..bigdata.dataset import _polars_filter
            df = _polars_filter(df, filter)
        return {k: int(v) for k, v in df[target].drop_nulls().value_counts().iter_rows()}
    import duckdb
    con = duckdb.connect()
    if memory_limit:
        con.execute(f"SET memory_limit='{memory_limit}'")
    if temp_dir:
        con.execute(f"SET temp_directory='{str(temp_dir).replace(chr(92), '/')}'")
    q = f'SELECT "{target}" AS v, count(*) AS n FROM {src.duckdb_table()} WHERE "{target}" IS NOT NULL GROUP BY 1 LIMIT 100001'
    rows = con.execute(q).fetchall()
    con.close()
    return {k: int(v) for k, v in rows}


def _profile_partition(args) -> tuple:
    """Worker: sketch one partition (picklable, runs in another process)."""
    src, part_files, columns, filter, kinds, batch_rows, dedupe_bytes = args
    stats = {c: ColumnStats(c, kinds[c]) for c in columns}
    bloom = BloomFilter(max(1000, dedupe_bytes * 8 // 15), 0.001) if dedupe_bytes else None
    dups = 0
    for b in src.batches(columns=columns, filter=filter, batch_rows=batch_rows, files=part_files):
        for c in columns:
            if c in b.columns:
                stats[c].update(b[c])
        if bloom is not None:
            dups += int(bloom.insert(hash_rows(b)).sum())
    return stats, bloom, dups


def profile_data(data, target: str | None = None, *, level: str = "sample", task: str = "auto", sample_rows: int = 100_000,
                 columns=None, filter=None, workers: int = 1, memory_limit: str | None = None, temp_dir: str | None = None,
                 dedupe: bool = True, batch_rows: int = 65_536, seed: int = 0, onehot_max: int = 32) -> DataProfile:
    """Profile ``data`` at ``level`` ("metadata" | "sample" | "full"). ``workers > 1`` sketches file partitions in
    parallel processes and merges the sketches (full level)."""
    if level not in ("metadata", "sample", "full"):
        raise ValueError("level must be 'metadata', 'sample' or 'full'")
    t0 = time.perf_counter()
    src = as_source(data)
    schema = src.schema()
    if columns is not None:
        keep = set(columns) | ({target} if target else set())
        schema = {k: v for k, v in schema.items() if k in keep}
    if target is not None and target not in schema:
        raise KeyError(f"target column {target!r} not found; columns: {list(schema)}")
    rows = src.count_rows() if filter is None else None
    meta = src.parquet_meta()
    notes: list = []
    in_mem = None
    if meta is not None:
        in_mem = int(sum(m.uncompressed_bytes or 0 for k, m in meta["columns"].items() if k in schema) * 1.15)
    elif src.in_memory:
        in_mem = src.disk_bytes
    cols = {k: ColumnProfile(name=k, dtype=str(v), kind=_kind(v)) for k, v in schema.items()}
    if meta is not None:
        for k, m in meta["columns"].items():
            if k in cols:
                cols[k].memory_bytes = m.uncompressed_bytes
                if m.null_count is not None and rows:
                    cols[k].null_frac = m.null_count / rows
                cols[k].min, cols[k].max = m.min, m.max
    prof = DataProfile(level=level, format=src.format, disk_bytes=src.disk_bytes, rows=rows, rows_exact=rows is not None,
                       in_memory_bytes=in_mem, columns=cols, target=target, notes=notes)
    if level == "metadata":
        _assign_roles(cols, target, rows, onehot_max=onehot_max)
        prof.seconds = time.perf_counter() - t0
        return prof

    sample = src.block_sample(sample_rows, seed=seed, columns=list(schema), filter=filter)
    prof.sample_rows = sample.height
    if sample.height:
        bpr = sample.estimated_size() / sample.height
        if rows is None and src.disk_bytes and not src.in_memory:
            # rows unknown (CSV): bytes on disk / bytes per row in the source format, refined by the full pass
            sample_disk = max(1.0, sample.estimated_size() * (0.9 if src.format == "csv" else 0.4))
            rows = int(src.disk_bytes / (sample_disk / sample.height))
            prof.rows, prof.rows_exact = rows, False
            notes.append("row count estimated from file size (CSV has no footer); the full pass counts exactly")
        if rows:      # footers under-count dictionary-encoded strings: take the larger of the two estimates
            prof.in_memory_bytes = max(prof.in_memory_bytes or 0, int(bpr * rows))
    for k in schema:
        if k in sample.columns:
            sp = _sample_column(k, sample[k], rows)
            sp.memory_bytes = cols[k].memory_bytes or (int(sample[k].estimated_size() / max(1, sample.height) * (rows or 0)) or None)
            if meta is None or cols[k].null_frac == 0:
                pass
            else:
                sp.null_frac = cols[k].null_frac
            if sp.min is None:
                sp.min, sp.max = cols[k].min, cols[k].max
            cols[k] = sp

    if level == "full":
        kinds = {k: _kind(v) for k, v in schema.items()}
        stats = {k: ColumnStats(k, kinds[k]) for k in schema}
        bloom, dups = None, 0
        dedupe_bytes = 0
        if dedupe and rows:
            dedupe_bytes = BloomFilter.bytes_for(rows, 0.001)
        if workers > 1 and not src.in_memory and len(src.files) > 1:
            from ..bigdata.executor import LocalExecutor
            groups = [src.files[i::workers] for i in range(workers)]
            ex = LocalExecutor(workers, processes=True)
            try:
                args = [(src, g, list(schema), filter, kinds, batch_rows, dedupe_bytes // workers) for g in groups if g]
                results = ex.map(_profile_partition, args)
            finally:
                ex.shutdown()
            for st, _b, d in results:
                for k, s in st.items():
                    stats[k].merge(s)
                dups += d
            notes.append(f"sketched on {workers} worker processes and merged; duplicate count is per worker "
                         "(rows repeated across workers are not counted)")
        else:
            bloom = BloomFilter(max(1000, rows or 1_000_000), 0.001) if dedupe else None
            n = 0
            for b in src.batches(columns=list(schema), filter=filter, batch_rows=batch_rows):
                n += b.height
                for k in schema:
                    if k in b.columns:
                        stats[k].update(b[k])
                if bloom is not None:
                    dups += int(bloom.insert(hash_rows(b)).sum())
        total = max((s.count for s in stats.values()), default=0)
        prof.rows, prof.rows_exact = total, True
        if not src.in_memory and prof.in_memory_bytes and sample.height:
            prof.in_memory_bytes = int(sample.estimated_size() / sample.height * total) if meta is None else prof.in_memory_bytes
        for k, st in stats.items():
            cp = _from_stats(st, str(schema[k]))
            cp.memory_bytes = cols[k].memory_bytes
            cp.avg_length = cp.avg_length if cp.avg_length is not None else cols[k].avg_length
            cols[k] = cp
        prof.sketch_memory_bytes = sum(s.memory_bytes for s in stats.values()) + (bloom.memory_bytes if bloom else 0)
        if dedupe:
            prof.duplicates, prof.duplicates_method = dups, "Bloom filter, 0.1% false-positive rate"
        rows = total
    _assign_roles(cols, target, prof.rows, onehot_max=onehot_max)
    if target is not None:
        tc = cols[target]
        prof.task = _target_task(tc, task)
        if prof.task == "classification":
            counts = target_distribution(src, target, filter=filter, memory_limit=memory_limit, temp_dir=temp_dir)
            if len(counts) > 100_000:
                raise ValueError(f"target {target!r} has over 100,000 distinct values: not a classification target")
            prof.class_counts = dict(sorted(counts.items(), key=lambda kv: str(kv[0])))
            prof.classes = list(prof.class_counts)
    prof.seconds = time.perf_counter() - t0
    return prof
