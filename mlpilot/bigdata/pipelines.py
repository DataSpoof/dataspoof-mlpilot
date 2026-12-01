"""Distributed pipelines for every modality, on one execution layer (``Job`` + ``Executor``).

Tabular: ``transform`` (a fitted MLPilot ``Pipeline`` or any frame function over every partition),
``fit_on_sample`` (learn a pipeline's rules on a streaming sample, replay them on everything),
``aggregate`` (map-side partial aggregates merged exactly: count / sum / min / max / mean / std),
``join`` (out-of-core hash join with DuckDB, or Polars streaming).

Media (images, audio, video, documents): ``process_media`` turns a dataset of file *references* into
partitions, decodes and processes each in bounded batches on the workers (quality checks, features,
embeddings, transcription - any per-item function), and writes metadata + vectors to Parquet. The
driver never holds decoded media. Ready-made item functions: ``image_item``, ``audio_item``,
``video_item``, ``text_item``.

``FeatureCache`` makes every step reusable: a partition's output is keyed by the input files'
identity + the transformation's config / code version, so re-running with unchanged inputs and
settings reuses earlier embeddings, MFCCs or text features instead of recomputing them.
"""

from __future__ import annotations

import hashlib
import inspect
import json
from pathlib import Path
from typing import Callable

import numpy as np
import polars as pl

# ── feature cache ────────────────────────────────────────────────────────────


class FeatureCache:
    """Content-addressed cache of computed features (local folder or any fsspec URI)."""

    def __init__(self, uri: str = ".mlpilot_cache/features", storage_options: dict | None = None):
        import fsspec
        self.uri = uri.rstrip("/")
        self.fs, self.root = fsspec.core.url_to_fs(self.uri, **(storage_options or {}))
        self.fs.makedirs(self.root, exist_ok=True)
        self.hits = self.misses = 0

    @staticmethod
    def key(inputs, config: dict, fn: Callable | None = None) -> str:
        """Identity of (input data, configuration, code)."""
        h = hashlib.sha256()
        for i in inputs:
            h.update(str(i).encode())
        h.update(json.dumps(config, sort_keys=True, default=str).encode())
        if fn is not None:
            try:
                h.update(inspect.getsource(fn).encode())
            except (OSError, TypeError):
                h.update(getattr(fn, "__qualname__", repr(fn)).encode())
        return h.hexdigest()[:32]

    def _path(self, key: str) -> str:
        return f"{self.root}/{key[:2]}/{key}.parquet"

    def get(self, key: str) -> pl.DataFrame | None:
        p = self._path(key)
        if self.fs.exists(p):
            self.hits += 1
            with self.fs.open(p, "rb") as fh:
                return pl.read_parquet(fh)
        self.misses += 1
        return None

    def put(self, key: str, df: pl.DataFrame):
        p = self._path(key)
        self.fs.makedirs(p.rsplit("/", 1)[0], exist_ok=True)
        tmp = p + ".tmp"
        with self.fs.open(tmp, "wb") as fh:
            df.write_parquet(fh)
        self.fs.mv(tmp, p)

    def cached(self, fn: Callable, *, config: dict | None = None, input_key: Callable | None = None):
        """Wrap a frame function so identical input batches + config return the cached output."""
        def wrapper(df: pl.DataFrame) -> pl.DataFrame:
            k = self.key([(input_key or _content_key)(df)], config or {}, fn)
            hit = self.get(k)
            if hit is not None:
                return hit
            out = fn(df)
            self.put(k, out)
            return out
        wrapper.__qualname__ = f"cached({getattr(fn, '__qualname__', 'fn')})"
        return wrapper

    def stats(self) -> dict:
        return {"hits": self.hits, "misses": self.misses}


def _content_key(df: pl.DataFrame) -> str:
    if not df.width or not df.height:
        return f"empty|{df.columns}"
    return f"{int(df.hash_rows(seed=0).sum())}|{df.height}|{df.columns}"


class _Cached:
    """Picklable partition function whose outputs are cached by the partition's *content* + config + code."""

    def __init__(self, fn, cache_uri: str, config: dict, storage_options=None):
        self.fn, self.cache_uri, self.config, self.storage_options = fn, cache_uri, config, storage_options

    def __call__(self, df: pl.DataFrame) -> pl.DataFrame:
        cache = FeatureCache(self.cache_uri, self.storage_options)
        k = FeatureCache.key([_content_key(df)], self.config, self.fn)
        hit = cache.get(k)
        if hit is not None:
            return hit
        out = self.fn.transform(df) if hasattr(self.fn, "transform") else self.fn(df)
        cache.put(k, out)
        return out


# ── tabular ──────────────────────────────────────────────────────────────────

def transform(dataset, fn_or_pipeline, output: str, *, backend: str = "auto", workers: int | None = None, cache: str | None = None,
              config: dict | None = None, **job_kw):
    """Run a fitted MLPilot pipeline (``.transform``) or a ``DataFrame -> DataFrame`` function over every
    partition; returns the ``JobReport``. ``cache=`` a FeatureCache URI to reuse unchanged partitions' outputs."""
    from .jobs import Job
    fn = fn_or_pipeline
    if cache:
        fn = _Cached(fn_or_pipeline, cache, config or {})
    return Job(job_kw.pop("name", "transform"), dataset, fn, output, backend=backend, workers=workers, config=config, **job_kw).run()


def fit_on_sample(dataset, pipeline, *, n: int = 200_000, target: str | None = None, seed: int = 0):
    """Fit a pipeline's rules on a uniform streaming sample (imputation values, encodings, scalers ...)."""
    sample = dataset.sample(n, seed=seed)
    return pipeline.fit(sample) if target is None else pipeline.fit(sample, target)


_AGG = ("count", "sum", "min", "max", "mean", "std", "n_unique_approx")


def _partial(df: pl.DataFrame, by: list, cols: list) -> pl.DataFrame:
    exprs = [pl.len().alias("__n__")]
    for c in cols:
        x = pl.col(c).cast(pl.Float64)
        exprs += [x.count().alias(f"{c}__count"), x.sum().alias(f"{c}__sum"), (x * x).sum().alias(f"{c}__sumsq"),
                  x.min().alias(f"{c}__min"), x.max().alias(f"{c}__max")]
    return df.group_by(by).agg(exprs) if by else df.select(exprs)


class _PartialAgg:
    def __init__(self, dataset, by, cols, filter):
        self.dataset, self.by, self.cols, self.filter = dataset, by, cols, filter

    def __call__(self, part):
        df = self.dataset.read_partition(part, columns=list(self.by) + list(self.cols), filter=self.filter)
        return _partial(df, self.by, self.cols)


def aggregate(dataset, by=None, columns=None, *, backend: str = "auto", workers: int | None = None, filter=None,
              partition_size="128MB") -> pl.DataFrame:
    """Exact grouped count / sum / mean / std / min / max over any size: each worker aggregates its
    partition, the driver merges the small partial results (no full shuffle)."""
    from .executor import Executor
    by = [by] if isinstance(by, str) else list(by or [])
    if columns is None:
        sch = dataset.schema()
        columns = [c for c, t in sch.items() if c not in by and any(k in t.lower() for k in ("int", "float", "double", "decimal"))]
    cols = list(columns)
    parts = dataset.partitions(partition_size)
    with Executor.create(backend, workers=workers) as ex:
        partials = ex.map(_PartialAgg(dataset, by, cols, filter), parts)
    allp = pl.concat([p for p in partials if p.height], how="diagonal_relaxed")
    merged = [pl.col("__n__").sum().alias("rows")]
    for c in cols:
        merged += [pl.col(f"{c}__count").sum().alias(f"{c}__count"), pl.col(f"{c}__sum").sum().alias(f"{c}__sum"),
                   pl.col(f"{c}__sumsq").sum().alias(f"{c}__sumsq"), pl.col(f"{c}__min").min().alias(f"{c}_min"),
                   pl.col(f"{c}__max").max().alias(f"{c}_max")]
    out = allp.group_by(by).agg(merged) if by else allp.select(merged)
    final = [pl.col(k) for k in by] + [pl.col("rows")]
    for c in cols:
        n, s, ss = pl.col(f"{c}__count"), pl.col(f"{c}__sum"), pl.col(f"{c}__sumsq")
        final += [s.alias(f"{c}_sum"), (s / n).alias(f"{c}_mean"),
                  ((ss - s * s / n) / (n - 1)).sqrt().alias(f"{c}_std"), pl.col(f"{c}_min"), pl.col(f"{c}_max")]
    res = out.select(final)
    return res.sort(by) if by else res


def join(left, right, on, *, how: str = "inner", output: str | None = None, memory_limit: str = "4GB") -> pl.DataFrame | str:
    """Out-of-core join of two BigDatasets. DuckDB (spills to disk within ``memory_limit``) when installed,
    else the Polars streaming engine. With ``output=``, writes Parquet and returns the path."""
    on = [on] if isinstance(on, str) else list(on)
    try:
        import duckdb
        con = duckdb.connect()
        con.execute(f"SET memory_limit='{memory_limit}'")
        for name, ds in (("l", left), ("r", right)):
            paths = [f.path for f in ds.tabular_files]
            reader = "read_parquet" if ds.tabular_files[0].format == "parquet" else "read_csv_auto"
            con.execute(f"CREATE VIEW {name} AS SELECT * FROM {reader}({paths!r}, union_by_name=true)")
        using = ", ".join(on)
        lcols = {r[0] for r in con.execute("DESCRIBE l").fetchall()}
        rcols = [r[0] for r in con.execute("DESCRIBE r").fetchall() if r[0] not in on]
        right = ", ".join(f'r."{c}" AS "{c}_right"' if c in lcols else f'r."{c}"' for c in rcols)
        q = f"SELECT l.*{', ' + right if right else ''} FROM l {how.upper()} JOIN r USING ({using})"
        if output:
            Path(output).parent.mkdir(parents=True, exist_ok=True)
            con.execute(f"COPY ({q}) TO '{output}' (FORMAT PARQUET)")
            return output
        res = con.sql(q) if hasattr(con, "sql") else con.execute(q)
        fetch = next(getattr(res, m) for m in ("to_arrow_table", "fetch_arrow_table", "arrow") if hasattr(res, m))
        out = pl.from_arrow(fetch())
        return out if isinstance(out, pl.DataFrame) else out.to_frame()
    except ImportError:
        lf = left.scan().join(right.scan(), on=on, how=how, suffix="_right")
        if output:
            lf.sink_parquet(output)
            return output
        return lf.collect(engine="streaming")


# ── media ────────────────────────────────────────────────────────────────────

def image_item(path: str, *, embed: bool = True) -> dict:
    """Metadata, quality signals and a hand-crafted embedding for one image."""
    from ..media.image import dhash, open_image, sharpness
    im = open_image(path, "RGB")
    g = np.asarray(im.convert("L"), dtype=np.float32)
    row: dict = {"width": im.width, "height": im.height, "brightness": float(g.mean()), "contrast": float(g.std()),
                 "sharpness": sharpness(g[::max(1, g.shape[0] // 512), ::max(1, g.shape[1] // 512)]), "dhash": dhash(im)}
    if embed:
        from ..vision.encoders import handcrafted_vectors
        row["embedding"] = handcrafted_vectors([im])[0].astype(np.float32).tolist()
    return row


def audio_item(path: str, *, embed: bool = True) -> dict:
    """Signal statistics (duration, loudness, SNR, speech ratio, bandwidth ...) and an embedding for one clip."""
    from ..audio._io import load
    from ..audio.drift import clip_measures
    c = load(path, sr=16000)
    row = {k: v for k, v in clip_measures(c).items()}
    if embed:
        from ..audio.encoders import handcrafted_vector
        row["embedding"] = handcrafted_vector(c).astype(np.float32).tolist()
    return row


def video_item(path: str, *, frames: int = 8) -> dict:
    """Duration, resolution, scene count and motion statistics for one video (needs OpenCV)."""
    from ..media.video import detect_scenes, motion_features, read_frames, scan_videos
    info = scan_videos([path]).row(0, named=True)
    fr = read_frames(path, n=frames)
    return {**{k: info.get(k) for k in ("duration", "fps", "width", "height")}, "scenes": len(detect_scenes(path)),
            **{f"motion_{k}": v for k, v in motion_features(fr).items() if isinstance(v, (int, float))}}


def text_item(path: str) -> dict:
    """Language, length and quality signals for one document."""
    from ..text.documents import read_document
    from ..text.quality import text_stats
    d = read_document(path)
    st = text_stats(d.text[:20_000])
    return {"title": d.metadata.get("title"), "language": st["language"], "words": d.metadata.get("words"),
            "gibberish": st["gibberish"], "readability": st["readability"]}


ITEM_FUNCTIONS = {"image": image_item, "audio": audio_item, "video": video_item, "text": text_item}


class _MediaBatch:
    """Worker-side: process a partition of media references in small batches; failures become rows with an error."""

    def __init__(self, fn, batch_size: int):
        self.fn, self.batch_size = fn, batch_size

    def __call__(self, df: pl.DataFrame) -> pl.DataFrame:
        rows = []
        for path in df["path"].to_list():
            try:
                rows.append({"path": path, "error": None, **self.fn(path)})
            except Exception as exc:  # noqa: BLE001 - one bad file must not sink the partition
                rows.append({"path": path, "error": f"{type(exc).__name__}: {exc}"[:300]})
        return pl.DataFrame(rows, infer_schema_length=None)


class _RefDataset:
    """Wraps a media BigDataset so partitions read as frames of file references (path, size)."""

    def __init__(self, ds):
        self.ds = ds
        self.files, self.uri, self.storage = ds.files, ds.uri, ds.storage

    def fingerprint(self):
        return self.ds.fingerprint()

    @property
    def total_bytes(self):
        return self.ds.total_bytes

    def partitions(self, target):
        return self.ds.partitions(target)

    def read_partition(self, part, columns=None, filter=None):
        sizes = {f.path: f.size for f in self.ds.files}
        return pl.DataFrame({"path": part.files, "bytes": [sizes.get(p, 0) for p in part.files]})


def process_media(dataset, output: str, *, fn: Callable | str | None = None, backend: str = "auto", workers: int | None = None,
                  partition_size="64MB", batch_size: int = 32, **job_kw):
    """Process every media file with ``fn(path) -> dict`` (default by modality: ``image_item`` / ``audio_item`` /
    ``video_item`` / ``text_item``) on the workers and write one Parquet table of results (with an ``error``
    column for files that couldn't be processed). Checkpointed and resumable like any ``Job``."""
    from .jobs import Job
    mod = dataset.modality
    if fn is None or isinstance(fn, str):
        key = fn or mod
        if key not in ITEM_FUNCTIONS:
            raise ValueError(f"no default item function for modality '{key}': pass fn=")
        fn = ITEM_FUNCTIONS[key]
    return Job(job_kw.pop("name", f"process_{mod}"), _RefDataset(dataset), _MediaBatch(fn, batch_size), output, backend=backend,
               workers=workers, partition_size=partition_size, **job_kw).run()


def build_index(output: str, *, column: str = "embedding", storage_options=None):
    """A searchable nearest-neighbour index over embeddings written by ``process_media``."""
    from .jobs import job_output
    df = job_output(output, storage_options).filter(pl.col(column).is_not_null()).select("path", column).collect()
    X = np.asarray(df[column].to_list(), dtype=np.float32)
    X = X / np.maximum(np.linalg.norm(X, axis=1, keepdims=True), 1e-9)
    paths = df["path"].to_list()

    class Index:
        def search(self, vector, k: int = 5):
            q = np.asarray(vector, dtype=np.float32)
            q = q / (np.linalg.norm(q) or 1.0)
            sims = X @ q
            top = np.argsort(-sims)[:k]
            return [(paths[i], round(float(sims[i]), 4)) for i in top]

        def __len__(self):
            return len(paths)
    return Index()


def multimodal_join(tables: dict, on: str = "id", how: str = "left") -> pl.LazyFrame:
    """Join modality feature tables (lazy frames / output folders) on a shared key."""
    from .jobs import job_output
    frames = {k: (job_output(v) if isinstance(v, str) else v) for k, v in tables.items()}
    names = list(frames)
    out = frames[names[0]]
    for n in names[1:]:
        out = out.join(frames[n], on=on, how=how, suffix=f"_{n}")  # type: ignore[arg-type]
    return out


__all__ = ["FeatureCache", "transform", "fit_on_sample", "aggregate", "join", "process_media", "build_index",
           "image_item", "audio_item", "video_item", "text_item", "multimodal_join"]
