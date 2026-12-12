"""Intelligent data reduction: decide what does not need to be read, kept or computed before paying for it.

* :func:`column_pruning` - only the target and useful features are read; identifiers, constants,
  mostly-null and free-text columns are dropped, with the bytes saved per pass (from Parquet footers).
* :func:`predicate_pushdown` - how many row groups a filter skips using footer min / max statistics alone.
* :func:`select_features` - keep the input columns that carry signal (permutation importance of a gradient-
  boosted model on a pilot sample, summed back to each source column).
* :func:`dedupe` - streaming duplicate removal in fixed memory (Bloom filter) or exact (DuckDB, spills to SSD).
* :class:`IncrementalAggregator` - group-by aggregates kept as mergeable partials and updated with only the
  files that are new since the last run.
* :func:`adaptive_sample_size` - the smallest sample whose learning curve is within ``tolerance`` of the
  projected full-data quality.
"""

from __future__ import annotations

import dataclasses
import json
import time
from pathlib import Path

import numpy as np
import polars as pl

from ..bigdata.memory import format_size
from .sketches import BloomFilter, hash_rows
from .source import as_source

__all__ = [
    "DedupeReport",
    "IncrementalAggregator",
    "adaptive_sample_size",
    "column_pruning",
    "compact",
    "dedupe",
    "predicate_pushdown",
    "select_features",
    "small_files",
]


def column_pruning(profile, src, features: list | None = None) -> dict:
    """Which columns are read, which are dropped and why, and the I/O saved on every pass."""
    keep = list(features if features is not None else profile.features())
    if profile.target:
        keep.append(profile.target)
    meta = src.parquet_meta()
    all_cols = list(profile.columns)
    dropped = {c: profile.columns[c].reason or "not used" for c in all_cols if c not in keep}
    out = {"columns_total": len(all_cols), "columns_read": keep, "columns_dropped": dropped}
    if meta is not None:
        tot = sum(m.compressed_bytes or 0 for m in meta["columns"].values())
        kept = sum((meta["columns"][c].compressed_bytes or 0) for c in keep if c in meta["columns"])
        out.update(bytes_on_disk=tot, bytes_read_per_pass=kept, io_saved_pct=round(100 * (1 - kept / tot), 1) if tot else 0.0)
    return out


def _cond_excludes(cond, lo, hi) -> bool:
    """True when no value in [lo, hi] can satisfy ``cond``."""
    if lo is None or hi is None:
        return False
    try:
        if isinstance(cond, tuple) and len(cond) == 2:
            op, v = cond
            return {">": hi <= v, ">=": hi < v, "<": lo >= v, "<=": lo > v, "==": v < lo or v > hi, "!=": lo == hi == v}[op]
        if isinstance(cond, (list, set)):
            return all(v < lo or v > hi for v in cond)
        return cond < lo or cond > hi
    except TypeError:
        return False


def predicate_pushdown(src, filter: dict | None) -> dict:
    """Row groups a ``{"col": value | [values] | (op, value)}`` filter can skip from footer statistics alone."""
    if not filter or src.format != "parquet":
        return {"row_groups": None, "skipped": 0, "note": "no filter" if not filter else "statistics need Parquet"}
    import pyarrow.parquet as pq
    total = skipped = 0
    rows_total = rows_skipped = 0
    for f in src.files:
        with src._open(f.path) as fh:
            md = pq.ParquetFile(fh).metadata
        names = [md.schema.column(i).path for i in range(md.num_columns)]
        for g in range(md.num_row_groups):
            rg = md.row_group(g)
            total += 1
            rows_total += rg.num_rows
            for col, cond in filter.items():
                if col not in names:
                    continue
                st = rg.column(names.index(col)).statistics
                if st is not None and st.has_min_max and _cond_excludes(cond, st.min, st.max):
                    skipped += 1
                    rows_skipped += rg.num_rows
                    break
    return {"row_groups": total, "skipped": skipped, "rows_skipped": rows_skipped,
            "skipped_pct": round(100 * skipped / total, 1) if total else 0.0,
            "note": f"{skipped} of {total} row groups ({rows_skipped:,} rows) skipped from footer statistics"}


def select_features(X: np.ndarray, y: np.ndarray, names: list, inputs: list, task: str, *, min_share: float = 0.005,
                    seed: int = 0, max_rows: int = 50_000) -> dict:
    """Importance of each *input column* (its encoded features summed) from a gradient-boosted model on a
    sample; columns under ``min_share`` of the total are proposed for removal."""
    from sklearn.ensemble import (
        HistGradientBoostingClassifier,
        HistGradientBoostingRegressor,
    )
    if len(X) > max_rows:
        idx = np.random.default_rng(seed).choice(len(X), max_rows, replace=False)
        X, y = X[idx], y[idx]
    keep_rows = y >= 0 if task == "classification" else np.isfinite(y)
    X, y = X[keep_rows], y[keep_rows]
    cls = HistGradientBoostingClassifier if task == "classification" else HistGradientBoostingRegressor
    model = cls(max_iter=100, random_state=seed).fit(X, y)
    # split-gain importance is not exposed by sklearn's HGB: use the drop in training score per feature group
    from sklearn.inspection import permutation_importance
    pi = permutation_importance(model, X[:5000], y[:5000], n_repeats=2, random_state=seed)
    imp = np.maximum(pi.importances_mean, 0)
    by_input: dict = {c: 0.0 for c in inputs}
    for n, v in zip(names, imp):
        base = n.split("=")[0].split("#")[0].split("__")[0]
        if base in by_input:
            by_input[base] += float(v)
    tot = sum(by_input.values()) or 1.0
    share = {k: v / tot for k, v in sorted(by_input.items(), key=lambda kv: -kv[1])}
    return {"importance_share": share, "keep": [k for k, s in share.items() if s >= min_share],
            "drop": [k for k, s in share.items() if s < min_share], "method": "permutation importance, gradient boosting on a sample"}


def adaptive_sample_size(points: list, full_rows: int, *, tolerance: float = 0.002, higher_is_better: bool = True) -> dict:
    """From pilot (rows, metric, seconds) points: the projected full-data metric and the smallest sample within
    ``tolerance`` of it."""
    from ..mci.estimate import fit_curve
    params, p = fit_curve(points, higher_is_better)
    a, b, c = params["a"], params["b"], params["c"]
    sign = -1.0 if higher_is_better else 1.0

    def at(n):
        return a + sign * b * n ** (-c)
    full = at(max(full_rows, 1))
    n = max(p_["rows"] for p_ in points)
    while n < full_rows and abs(at(n) - full) > tolerance:
        n = int(n * 1.5) + 1
    return {"projected_full": float(full), "rows_needed": int(min(n, full_rows)), "time_exponent": p, "curve": params}


@dataclasses.dataclass
class DedupeReport:
    rows_in: int
    rows_out: int
    duplicates: int
    method: str
    memory_bytes: int
    seconds: float
    output: str | None

    def summary(self) -> str:
        return (f"dedupe ({self.method}): {self.rows_in:,} rows -> {self.rows_out:,} ({self.duplicates:,} duplicates removed) "
                f"in {self.seconds:.1f}s using {format_size(self.memory_bytes)}" + (f" -> {self.output}" if self.output else ""))


def dedupe(data, output: str, *, subset=None, method: str = "auto", fp_rate: float = 1e-4, batch_rows: int = 262_144,
           memory_limit: str | None = None, temp_dir: str | None = None, max_disk: str | None = None,
           expected_rows: int | None = None) -> DedupeReport:
    """Write ``data`` without duplicate rows (over ``subset`` columns, or all) to ``output`` (Parquet).

    ``method="bloom"`` streams once in fixed memory (a false positive drops a unique row with probability
    ``fp_rate``); ``"exact"`` uses DuckDB's ``DISTINCT`` with spilling (``memory_limit``, ``temp_dir``);
    ``"auto"`` picks exact when the hash table fits ``memory_limit``, else Bloom."""
    import pyarrow.parquet as pq
    src = as_source(data)
    rows = expected_rows or src.count_rows() or 0
    t = time.perf_counter()
    Path(output).parent.mkdir(parents=True, exist_ok=True)
    from ..bigdata.memory import parse_size
    limit = parse_size(memory_limit) if memory_limit else 0
    if method == "auto":
        method = "exact" if (not src.in_memory and limit and rows * 48 < limit * 0.5) or src.in_memory else "bloom"
    if method == "exact":
        if src.in_memory:
            df = src.frame.unique(subset=subset, keep="first", maintain_order=True)
            df.write_parquet(output)
            return DedupeReport(src.frame.height, df.height, src.frame.height - df.height, "exact (Polars)", int(df.estimated_size()),
                                time.perf_counter() - t, output)
        import duckdb
        con = duckdb.connect()
        if memory_limit:
            con.execute(f"SET memory_limit='{memory_limit}'")
        if temp_dir:
            con.execute(f"SET temp_directory='{str(temp_dir).replace(chr(92), '/')}'")
        if max_disk:
            con.execute(f"SET max_temp_directory_size='{max_disk}'")
        con.execute("SET preserve_insertion_order=false")
        tbl = src.duckdb_table()
        n_in = (con.execute(f"SELECT count(*) FROM {tbl}").fetchone() or (0,))[0]
        if subset:
            cols = ", ".join(f'"{c}"' for c in subset)
            q = f"SELECT * FROM {tbl} QUALIFY row_number() OVER (PARTITION BY {cols}) = 1"
        else:
            q = f"SELECT DISTINCT * FROM {tbl}"
        out = str(output).replace("\\", "/")
        con.execute(f"COPY ({q}) TO '{out}' (FORMAT parquet, COMPRESSION zstd)")
        n_out = (con.execute(f"SELECT count(*) FROM read_parquet('{out}')").fetchone() or (0,))[0]
        con.close()
        return DedupeReport(int(n_in), int(n_out), int(n_in - n_out), "exact (DuckDB, spills to disk)", limit,
                            time.perf_counter() - t, output)
    bloom = BloomFilter(max(1000, rows or 10_000_000), fp_rate)
    writer = None
    n_in = n_out = 0
    try:
        for b in src.batches(batch_rows=batch_rows):
            n_in += b.height
            key = b.select(subset) if subset else b
            seen = bloom.insert(hash_rows(key))
            fresh = b.filter(pl.Series(~seen))
            n_out += fresh.height
            tbl = fresh.to_arrow()
            if writer is None:
                writer = pq.ParquetWriter(output, tbl.schema, compression="zstd")
            writer.write_table(tbl.cast(writer.schema) if tbl.schema != writer.schema else tbl)
    finally:
        if writer is not None:
            writer.close()
    return DedupeReport(n_in, n_out, n_in - n_out, f"Bloom filter (false-positive rate {fp_rate})", bloom.memory_bytes,
                        time.perf_counter() - t, output)


def small_files(src, *, min_file_bytes: int = 32 * 1024 ** 2) -> dict | None:
    """The small-file problem, measured: many files below ``min_file_bytes`` each cost an open, a footer read and
    a scheduling slot. ``None`` when the dataset is fine (fewer than 64 files or a large enough average)."""
    files = src.files
    if len(files) < 64:
        return None
    sizes = np.array([f.size for f in files], dtype=np.int64)
    small = int((sizes < min_file_bytes).sum())
    if small < len(files) * 0.5:
        return None
    return {"files": len(files), "small_files": small, "median_bytes": int(np.median(sizes)), "total_bytes": int(sizes.sum()),
            "advice": f"{small:,} of {len(files):,} files are under {format_size(min_file_bytes)} (median "
                      f"{format_size(int(np.median(sizes)))}): compact them once with mlpilot.zerogpu.compact()"}


def compact(data, output: str, *, target_file_bytes: str | int = "256MB", columns=None, filter=None,
            compression: str = "zstd", partition_by=None) -> dict:
    """Rewrite many small files as few large Parquet files of about ``target_file_bytes`` (on disk), streaming
    batch by batch in bounded memory. Rows per file come from the measured on-disk bytes per row."""
    from ..bigdata.memory import parse_size
    src = as_source(data)
    if src.in_memory:
        raise ValueError("compact() rewrites files: give a path, folder, glob or bucket prefix")
    target = parse_size(target_file_bytes)
    rows = src.count_rows(exact=True) or 0
    per_row = (src.disk_bytes / rows) if rows else 64.0
    rows_per_file = int(max(100_000, target / max(1.0, per_row)))
    before = len(src.files)
    out = src.dataset.to_parquet(output, rows_per_file=rows_per_file, compression=compression, columns=columns, filter=filter,
                                 partition_by=partition_by)
    after = as_source(output)
    return {"files_before": before, "files_after": len(after.files), "rows": out["rows"], "rows_per_file": rows_per_file,
            "bytes_before": src.disk_bytes, "bytes_after": after.disk_bytes, "output": output}


class IncrementalAggregator:
    """Group-by aggregates over a growing dataset, updated with only new or changed files.

    >>> agg = IncrementalAggregator("state/", by=["merchant"], sums=["amount"], mins=["amount"], maxs=["amount"])
    >>> agg.update("s3://lake/transactions/")     # first run: every file; later runs: only new files
    >>> agg.result()                               # count, sum, mean, min, max per merchant

    Partials (count, sum, min, max) are mergeable, so the state is a small Parquet table whatever the data size.
    """

    def __init__(self, state_dir, *, by: list, sums=(), mins=(), maxs=(), memory_limit: str | None = None):
        self.state_dir = Path(state_dir)
        self.state_dir.mkdir(parents=True, exist_ok=True)
        self.by, self.sums, self.mins, self.maxs = list(by), list(sums), list(mins), list(maxs)
        self.memory_limit = memory_limit

    @property
    def _table(self) -> Path:
        return self.state_dir / "partials.parquet"

    def _aggs(self, src_cols=True) -> list:
        e = [pl.len().alias("__count") if src_cols else pl.col("__count").sum()]
        for c in self.sums:
            e.append(pl.col(c).sum().alias(f"sum_{c}") if src_cols else pl.col(f"sum_{c}").sum())
        for c in self.mins:
            e.append(pl.col(c).min().alias(f"min_{c}") if src_cols else pl.col(f"min_{c}").min())
        for c in self.maxs:
            e.append(pl.col(c).max().alias(f"max_{c}") if src_cols else pl.col(f"max_{c}").max())
        return e

    def update(self, data) -> dict:
        from ..bigdata.dataset import open_dataset
        ds = open_dataset(str(data)) if not hasattr(data, "new_files") else data
        state = self.state_dir / "files.json"
        new = ds.new_files(state)
        t = time.perf_counter()
        if not new:
            return {"new_files": 0, "groups": self._groups(), "seconds": 0.0}
        sub = ds.subset(new)
        cols = list(dict.fromkeys(self.by + self.sums + self.mins + self.maxs))
        partial = sub.scan().select(cols).group_by(self.by).agg(self._aggs(True)).collect(engine="streaming")
        if self._table.exists():
            old = pl.read_parquet(self._table)
            partial = pl.concat([old, partial], how="diagonal_relaxed").group_by(self.by).agg(self._aggs(False))
        tmp = self._table.with_suffix(".tmp")
        partial.write_parquet(tmp)
        tmp.replace(self._table)
        ds.commit_files(state, new)
        (self.state_dir / "meta.json").write_text(json.dumps({"by": self.by, "updated_files": len(new)}))
        return {"new_files": len(new), "groups": partial.height, "seconds": time.perf_counter() - t}

    def _groups(self) -> int:
        return pl.scan_parquet(self._table).select(pl.len()).collect().item() if self._table.exists() else 0

    def result(self) -> pl.DataFrame:
        if not self._table.exists():
            return pl.DataFrame()
        df = pl.read_parquet(self._table).rename({"__count": "count"})
        return df.with_columns([(pl.col(f"sum_{c}") / pl.col("count")).alias(f"mean_{c}") for c in self.sums])
