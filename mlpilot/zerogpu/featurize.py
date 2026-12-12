"""Streaming featurizer: turns any record batch into a fixed-width float32 matrix with statistics learned once,
from the profile, so batch 1 and batch 10,000 are encoded identically and nothing needs the whole dataset.

* numeric - median imputation (KLL / sample quantile), a missing-value indicator, clipping to a widened
  [p1, p99] range, standardisation.
* boolean - 0 / 1 with a missing indicator.
* datetime - days since epoch (standardised), month, day of week, hour.
* categorical (few values) - one-hot of every value seen in the profile, plus "other".
* high-cardinality - the signed hashing trick into ``hash_dims`` columns: fixed width for millions of
  values (merchant ids, zip codes), no vocabulary held in memory.

The output width is known before any data is read, which is what lets the planner compute memory.
"""

from __future__ import annotations

import numpy as np
import polars as pl

from .sketches import hash_buckets, hash_strings

__all__ = ["StreamingFeaturizer"]


def _units_per_day(dtype: str) -> float:
    """Integer units per day of a Polars temporal dtype (what ``cast(Int64)`` returns)."""
    d = dtype.lower()
    if d.startswith("date") and not d.startswith("datetime"):
        return 1.0
    for unit, per in (("ns", 86_400e9), ("us", 86_400e6), ("ms", 86_400e3)):
        if f"'{unit}'" in d or f'"{unit}"' in d or f"({unit}" in d:
            return per
    return 86_400e6


class StreamingFeaturizer:
    def __init__(self, *, onehot_max: int = 32, hash_dims: int = 32, clip: bool = True, missing_indicators: bool = True):
        self.onehot_max, self.hash_dims, self.clip, self.missing_indicators = onehot_max, hash_dims, clip, missing_indicators
        self.specs: list = []
        self.feature_names_: list = []
        self.target: str | None = None
        self.task: str | None = None
        self.classes_: list | None = None

    group = 16                     # expressions evaluated per Polars call in transform()

    # ------------------------------------------------------------------------------------------ fit
    def fit(self, profile, features=None) -> StreamingFeaturizer:
        """Learn the encoding from a :class:`~mlpilot.zerogpu.DataProfile` (no data pass)."""
        self.target, self.task = profile.target, profile.task
        self.classes_ = list(profile.classes) if profile.classes is not None else None
        use = list(features) if features is not None else profile.features()
        names: list = []
        for name in use:
            c = profile.columns[name]
            role = c.role if c.role != "target" else "numeric"
            ind = self.missing_indicators and c.null_frac > 0.0005
            if role == "numeric":
                q = c.quantiles
                med = q.get(0.5, c.mean if c.mean is not None else 0.0)
                lo, hi = q.get(0.01), q.get(0.99)
                if lo is not None and hi is not None and self.clip:
                    span = (hi - lo) or abs(hi) or 1.0
                    lo, hi = lo - 0.5 * span, hi + 0.5 * span
                else:
                    lo = hi = None
                mean = c.mean if c.mean is not None else med
                std = c.std if c.std else 1.0
                self.specs.append({"col": name, "kind": "numeric", "median": float(med if med is not None else 0.0),
                                   "lo": lo, "hi": hi, "mean": float(mean or 0.0), "std": float(std), "ind": ind})
                names.append(name)
            elif role == "boolean":
                self.specs.append({"col": name, "kind": "boolean", "ind": ind})
                names.append(name)
            elif role == "datetime":
                per_day = _units_per_day(c.dtype)
                self.specs.append({"col": name, "kind": "datetime", "ind": ind, "dtype": c.dtype,
                                   "mean_days": float((c.mean or 0.0) / per_day),
                                   "std_days": float(max(1.0, (c.std or 0.0) / per_day))})
                names += [f"{name}__days", f"{name}__month", f"{name}__dow", f"{name}__hour"]
            elif role == "categorical":
                values = [v for v, _ in c.top][: self.onehot_max]
                self.specs.append({"col": name, "kind": "onehot", "values": [None if v is None else str(v) for v in values],
                                   "ind": False})
                names += [f"{name}={v}" for v in values] + [f"{name}=__other__"]
            elif role == "high_cardinality":
                self.specs.append({"col": name, "kind": "hash", "dims": self.hash_dims, "ind": ind})
                names += [f"{name}#h{i}" for i in range(self.hash_dims)]
            else:
                continue
            if ind and role in ("numeric", "boolean", "datetime", "high_cardinality"):
                names.append(f"{name}__missing")
        self.feature_names_ = names
        return self

    @property
    def n_features(self) -> int:
        return len(self.feature_names_)

    @property
    def input_columns(self) -> list:
        return [s["col"] for s in self.specs]

    def bytes_per_row(self) -> int:
        return 4 * max(1, self.n_features)

    # ------------------------------------------------------------------------------------------ transform
    def transform(self, df: pl.DataFrame) -> np.ndarray:
        n = df.height
        exprs: list = []
        order: list = []           # ("expr", k) placeholders or ("block", array)
        for s in self.specs:
            col = s["col"]
            present = col in df.columns
            c = pl.col(col) if present else pl.lit(None)
            if s["kind"] == "numeric":
                x = c.cast(pl.Float64)
                x = pl.when(x.is_finite()).then(x).otherwise(None) if present else x
                filled = x.fill_null(s["median"])
                if s["lo"] is not None:
                    filled = filled.clip(s["lo"], s["hi"])
                exprs.append(((filled - s["mean"]) / s["std"]).cast(pl.Float32).alias(f"f{len(exprs)}"))
                if s["ind"]:
                    exprs.append(x.is_null().cast(pl.Float32).alias(f"f{len(exprs)}"))
            elif s["kind"] == "boolean":
                x = c.cast(pl.Float32)
                exprs.append(x.fill_null(0.0).alias(f"f{len(exprs)}"))
                if s["ind"]:
                    exprs.append(x.is_null().cast(pl.Float32).alias(f"f{len(exprs)}"))
            elif s["kind"] == "datetime":
                x = c.cast(pl.Datetime("us")) if present else pl.lit(None, dtype=pl.Datetime("us"))
                days = x.dt.epoch("d").cast(pl.Float64)
                exprs.append(((days.fill_null(s["mean_days"]) - s["mean_days"]) / s["std_days"]).cast(pl.Float32).alias(f"f{len(exprs)}"))
                exprs.append(((x.dt.month().cast(pl.Float32) - 1) / 11).fill_null(0.5).alias(f"f{len(exprs)}"))
                exprs.append((x.dt.weekday().cast(pl.Float32) - 1).truediv(6).fill_null(0.5).alias(f"f{len(exprs)}"))
                exprs.append((x.dt.hour().cast(pl.Float32) / 23).fill_null(0.5).alias(f"f{len(exprs)}"))
                if s["ind"]:
                    exprs.append(x.is_null().cast(pl.Float32).alias(f"f{len(exprs)}"))
            elif s["kind"] == "onehot":
                x = c.cast(pl.String)
                known = [v for v in s["values"] if v is not None]
                for v in s["values"]:
                    e = x.is_null() if v is None else (x == v).fill_null(False)
                    exprs.append(e.cast(pl.Float32).alias(f"f{len(exprs)}"))
                other = ~(x.is_in(known).fill_null(False)) & (x.is_not_null() if None in s["values"] else pl.lit(True))
                exprs.append(other.cast(pl.Float32).alias(f"f{len(exprs)}"))
            elif s["kind"] == "hash":
                if exprs:
                    order.append(("expr", exprs))
                    exprs = []
                order.append(("block", self._hashed(df, s, n)))
                if s["ind"]:
                    exprs.append(c.is_null().cast(pl.Float32).alias(f"f{len(exprs)}"))
        if exprs:
            order.append(("expr", exprs))
        X = np.empty((n, self.n_features), dtype=np.float32)       # filled column by column: no hstack copy
        if n == 0:
            return X
        col = 0
        for kind, item in order:
            if kind == "block":
                X[:, col:col + item.shape[1]] = item
                col += item.shape[1]
                continue
            # a few expressions at a time, each column copied straight into X: the transient is
            # `group` float32 columns, not a second (n x features) matrix
            for g in range(0, len(item), self.group):
                part = df.select(item[g:g + self.group]) if df.width else pl.select(item[g:g + self.group])
                for s in part.iter_columns():
                    X[:, col] = s.to_numpy()
                    col += 1
                del part
        return X

    def _hashed(self, df: pl.DataFrame, s: dict, n: int) -> np.ndarray:
        dims = s["dims"]
        out = np.zeros(n * dims, dtype=np.float32)
        if s["col"] not in df.columns:
            return out.reshape(n, dims)
        col = df[s["col"]].cast(pl.String)
        valid = col.is_not_null().to_numpy()
        rows = np.flatnonzero(valid)
        if rows.size:
            idx, sign = hash_buckets(hash_strings(col), dims)
            out += np.bincount(rows * dims + idx, weights=sign, minlength=n * dims).astype(np.float32)
        return out.reshape(n, dims)

    def target_array(self, df: pl.DataFrame) -> np.ndarray:
        """Labels as class indices (classification, -1 for unseen) or float64 values (regression)."""
        t = df[str(self.target)]
        if self.task == "classification":
            mapping = {str(c): i for i, c in enumerate(self.classes_ or [])}
            return t.cast(pl.String).replace_strict(mapping, default=-1, return_dtype=pl.Int64).fill_null(-1).to_numpy()
        return t.cast(pl.Float64).to_numpy()

    def decode(self, idx) -> list:
        return [(self.classes_ or [])[i] for i in np.asarray(idx, dtype=int)]

    def describe(self) -> dict:
        kinds: dict = {}
        for s in self.specs:
            kinds[s["kind"]] = kinds.get(s["kind"], 0) + 1
        return {"inputs": len(self.specs), "features": self.n_features, "by_kind": kinds}
