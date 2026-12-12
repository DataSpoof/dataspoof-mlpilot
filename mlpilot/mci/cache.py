"""Computation elimination: don't recompute what hasn't changed.

>>> cache = ComputeCache(".mlpilot-cache")
>>> @cache.cached
... def build_features(df, window=30):
...     ...                                       # expensive
>>> X = build_features(df)                        # computed and stored
>>> X = build_features(df)                        # same code, same data, same arguments: loaded, not computed

>>> out = cache.fit_transform(pipeline, df)       # reuses the longest unchanged prefix of a Pipeline
>>> cache.stats()                                 # hits, misses, compute time saved, bytes stored

A result is keyed by the function's identity **and its source code** (editing the function invalidates
it), a fingerprint of each argument (DataFrames by their content, arrays by their bytes, the rest by
value) and an optional ``version``. For an MLPilot ``Pipeline``, every step prefix is keyed by the input
data's fingerprint and the configuration of the steps so far: change step 5 and steps 1-4 come from the
cache, fitted state included (stored as the pipeline's own JSON, never pickled), and only 5 onwards run.

Storage is a directory: Parquet for frames, ``.npy`` for arrays, JSON for plain values, and pickle only
for other Python objects (a cache directory is trusted like your own code: keep it private). Entries
record how long they took to compute, so ``stats()`` reports the time saved; ``prune(max_bytes)`` evicts
the least recently used.
"""

from __future__ import annotations

import functools
import hashlib
import inspect
import json
import os
import pickle
import shutil
import time
from pathlib import Path

import numpy as np


def fingerprint(obj) -> str:
    """A content hash of a value (DataFrames by content, arrays by bytes, containers recursively)."""
    h = hashlib.sha256()
    _feed(h, obj)
    return h.hexdigest()[:32]


def _feed(h, obj):
    try:
        import polars as pl
        if isinstance(obj, pl.LazyFrame):
            obj = obj.collect()
        if isinstance(obj, pl.DataFrame):
            h.update(b"pl.DataFrame")
            h.update(json.dumps({k: str(v) for k, v in obj.schema.items()}).encode())
            h.update(str(obj.shape).encode())
            if obj.height:
                h.update(obj.hash_rows(seed=0).to_numpy().tobytes())
            return
        if isinstance(obj, pl.Series):
            _feed(h, obj.to_frame())
            return
    except ImportError:
        pass
    try:
        import pandas as pd
        if isinstance(obj, (pd.DataFrame, pd.Series)):
            h.update(b"pandas")
            h.update(str(getattr(obj, "dtypes", "")).encode())
            h.update(pd.util.hash_pandas_object(obj, index=True).to_numpy().tobytes())
            return
    except ImportError:
        pass
    if isinstance(obj, np.ndarray):
        h.update(f"np{obj.dtype}{obj.shape}".encode())
        h.update(np.ascontiguousarray(obj).tobytes())
    elif isinstance(obj, (bytes, bytearray)):
        h.update(bytes(obj))
    elif isinstance(obj, (str, int, float, bool, type(None))):
        h.update(repr(obj).encode())
    elif isinstance(obj, dict):
        for k in sorted(obj, key=repr):
            _feed(h, k)
            _feed(h, obj[k])
    elif isinstance(obj, (list, tuple, set, frozenset)):
        h.update(type(obj).__name__.encode())
        for v in (sorted(obj, key=repr) if isinstance(obj, (set, frozenset)) else obj):
            _feed(h, v)
    elif isinstance(obj, Path):
        st = obj.stat() if obj.exists() else None
        h.update(f"path:{obj}:{st.st_size if st else -1}:{st.st_mtime_ns if st else -1}".encode())
    elif callable(obj):
        h.update(_code_id(obj).encode())
    else:
        h.update(repr(obj).encode())


def _code_id(fn) -> str:
    try:
        src = inspect.getsource(fn)
    except (OSError, TypeError):
        code = getattr(fn, "__code__", None)
        # no source file (exec, REPL): the bytecode alone can't tell `x + 1` from `x + 2`; constants and names can
        src = (code.co_code.hex() + repr(code.co_consts) + repr(code.co_names)) if code is not None else repr(fn)
    return f"{getattr(fn, '__module__', '')}.{getattr(fn, '__qualname__', repr(fn))}:{hashlib.sha256(src.encode()).hexdigest()[:16]}"


class ComputeCache:
    def __init__(self, root=".mlpilot-cache", *, enabled: bool = True):
        self.root = Path(os.path.expanduser(str(root)))
        self.enabled = enabled
        self.hits = self.misses = 0
        self.saved_s = 0.0
        if enabled:
            self.root.mkdir(parents=True, exist_ok=True)

    # ── storage ─────────────────────────────────────────────────────────────
    def _dir(self, key: str) -> Path:
        return self.root / key[:2] / key

    def has(self, key: str) -> bool:
        return self.enabled and (self._dir(key) / "meta.json").exists()

    def get(self, key: str):
        d = self._dir(key)
        meta = json.loads((d / "meta.json").read_text(encoding="utf-8"))
        kind = meta["kind"]
        if kind == "polars":
            import polars as pl
            value = pl.read_parquet(d / "value.parquet")
        elif kind == "pandas":
            import pandas as pd
            value = pd.read_parquet(d / "value.parquet")
        elif kind == "numpy":
            value = np.load(d / "value.npy", allow_pickle=False)
        elif kind == "json":
            value = json.loads((d / "value.json").read_text(encoding="utf-8"))
        elif kind == "none":
            value = None
        else:
            value = pickle.loads((d / "value.pkl").read_bytes())  # noqa: S301 - a private, trusted cache directory
        meta["hits"] = meta.get("hits", 0) + 1
        meta["last_used"] = time.time()
        (d / "meta.json").write_text(json.dumps(meta), encoding="utf-8")
        self.hits += 1
        self.saved_s += float(meta.get("compute_s", 0.0))
        return value

    def put(self, key: str, value, *, compute_s: float = 0.0, label: str = "") -> None:
        if not self.enabled:
            return
        d = self._dir(key)
        tmp = d.with_name(d.name + f".tmp{os.getpid()}")
        shutil.rmtree(tmp, ignore_errors=True)
        tmp.mkdir(parents=True)
        kind = "pickle"
        try:
            import polars as pl
            if isinstance(value, pl.DataFrame):
                value.write_parquet(tmp / "value.parquet")
                kind = "polars"
        except ImportError:
            pass
        if kind == "pickle":
            try:
                import pandas as pd
                if isinstance(value, pd.DataFrame):
                    value.to_parquet(tmp / "value.parquet")
                    kind = "pandas"
            except Exception:  # noqa: BLE001 - no pyarrow, or unusual columns: pickle instead
                kind = "pickle"
        if kind == "pickle" and isinstance(value, np.ndarray) and value.dtype != object:
            np.save(tmp / "value.npy", value, allow_pickle=False)
            kind = "numpy"
        if kind == "pickle" and value is None:
            kind = "none"
        if kind == "pickle":
            try:
                (tmp / "value.json").write_text(json.dumps(value), encoding="utf-8")
                kind = "json"
            except (TypeError, ValueError):
                (tmp / "value.pkl").write_bytes(pickle.dumps(value, protocol=pickle.HIGHEST_PROTOCOL))
        size = sum(f.stat().st_size for f in tmp.iterdir())
        (tmp / "meta.json").write_text(json.dumps({"key": key, "kind": kind, "label": label, "compute_s": round(compute_s, 6),
                                                   "bytes": size, "created": time.time(), "last_used": time.time(), "hits": 0}),
                                       encoding="utf-8")
        shutil.rmtree(d, ignore_errors=True)
        os.replace(tmp, d)

    # ── functions ───────────────────────────────────────────────────────────
    def key_for(self, fn, args=(), kwargs=None, *, version=None) -> str:
        sig = inspect.signature(fn)
        try:
            bound = sig.bind(*args, **(kwargs or {}))
            bound.apply_defaults()
            payload = dict(bound.arguments)
        except TypeError:
            payload = {"args": args, "kwargs": kwargs or {}}
        return hashlib.sha256(f"{_code_id(fn)}|{version}|{fingerprint(payload)}".encode()).hexdigest()

    def cached(self, fn=None, *, version=None):
        """Decorator: reuse a call's result when the code, the arguments (by content) and ``version`` match."""
        def deco(f):
            @functools.wraps(f)
            def inner(*args, **kwargs):
                if not self.enabled:
                    return f(*args, **kwargs)
                key = self.key_for(f, args, kwargs, version=version)
                if self.has(key):
                    return self.get(key)
                self.misses += 1
                t0 = time.perf_counter()
                out = f(*args, **kwargs)
                self.put(key, out, compute_s=time.perf_counter() - t0, label=f.__qualname__)
                return out
            inner.cache = self  # type: ignore[attr-defined]
            return inner
        return deco(fn) if fn is not None else deco

    # ── pipelines ───────────────────────────────────────────────────────────
    def fit_transform(self, pipeline, df, *, min_step_seconds: float = 0.0):
        """``pipeline.fit_transform(df)``, reusing the longest prefix of steps whose input and
        configuration haven't changed (fitted state included). Prefixes that took less than
        ``min_step_seconds`` to compute aren't stored."""
        import polars as pl

        from ..core.pipeline import _jsonable, _now, _schema
        if not isinstance(df, pl.DataFrame):
            df = pl.from_pandas(df)
        input_fp = fingerprint(df)
        input_schema = _schema(df)
        target = pipeline.target if pipeline.target and pipeline.target in df.columns else None
        cfgs = [json.dumps(s.to_dict(include_state=False), sort_keys=True, default=str) for s in pipeline.steps]
        keys = [hashlib.sha256(f"pipe|{input_fp}|{pipeline.target}|{'|'.join(cfgs[:i])}".encode()).hexdigest()
                for i in range(1, len(cfgs) + 1)]
        start = 0
        for i in range(len(keys), 0, -1):
            if self.has(keys[i - 1]):
                saved = self.get(keys[i - 1] + "-state")
                df = self.get(keys[i - 1])
                for step, st in zip(pipeline.steps[:i], saved["states"]):
                    step.state_ = st
                start = i
                break
        if start == 0:
            self.misses += 1
        for i in range(start, len(pipeline.steps)):
            step = pipeline.steps[i]
            step._pipeline_target = pipeline.target
            t0 = time.perf_counter()
            df = pipeline._apply(step, df, "fit", target)
            took = time.perf_counter() - t0
            if took >= min_step_seconds or i == len(pipeline.steps) - 1:
                states = [s.to_dict(include_state=True).get("state") for s in pipeline.steps[: i + 1]]
                self.put(keys[i], df, compute_s=took, label=f"{pipeline.name} step {i + 1}")
                self.put(keys[i] + "-state", {"states": _jsonable(states)}, label="state")   # as Pipeline.save stores it
        pipeline.input_schema_, pipeline.output_schema_, pipeline.fitted_at_ = input_schema, _schema(df), _now()
        return df

    # ── housekeeping ────────────────────────────────────────────────────────
    def entries(self) -> list[dict]:
        out: list[dict] = []
        if not self.root.exists():
            return out
        for meta in self.root.glob("*/*/meta.json"):
            try:
                out.append(json.loads(meta.read_text(encoding="utf-8")))
            except (OSError, ValueError):
                continue
        return out

    def stats(self) -> dict:
        es = self.entries()
        return {"entries": len(es), "bytes": sum(e.get("bytes", 0) for e in es), "hits": self.hits, "misses": self.misses,
                "saved_seconds_this_session": round(self.saved_s, 3),
                "saved_seconds_all_time": round(sum(e.get("hits", 0) * e.get("compute_s", 0.0) for e in es), 3)}

    def prune(self, max_bytes: int) -> int:
        """Evict least-recently-used entries until the cache is under ``max_bytes``; returns how many."""
        es = sorted(self.entries(), key=lambda e: e.get("last_used", 0))
        total = sum(e.get("bytes", 0) for e in es)
        n = 0
        for e in es:
            if total <= max_bytes:
                break
            shutil.rmtree(self._dir(e["key"]), ignore_errors=True)
            total -= e.get("bytes", 0)
            n += 1
        return n

    def clear(self) -> None:
        shutil.rmtree(self.root, ignore_errors=True)
        self.root.mkdir(parents=True, exist_ok=True)
