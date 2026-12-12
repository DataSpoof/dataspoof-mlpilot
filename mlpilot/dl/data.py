"""Turn tables and arrays into training tensors, and keep the encoding to reuse at prediction time.

* A table (Polars / pandas) with a ``target`` column is **tabular**: numeric columns are imputed
  with the training mean and standardised; text / categorical / boolean columns are one-hot
  encoded (the 30 most frequent values, plus "other").
* Arrays (``(X, y)`` or ``{"x": X, "y": y}``) are typed by shape: ``(N, F)`` tabular,
  ``(N, T, F)`` **sequence** (time series, token embeddings, sensor windows) and ``(N, C, H, W)``
  or ``(N, H, W, C)`` **image**.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass, field

import numpy as np

MAX_LEVELS = 30


@dataclass
class Encoder:
    """What was learned from the training data, saved with the model."""
    kind: str                                    # tabular | sequence | image
    task: str                                    # classification | regression
    target: str | None = None
    numeric: list = field(default_factory=list)  # [{"name", "mean", "std"}]
    categorical: list = field(default_factory=list)   # [{"name", "levels"}]
    classes: list | None = None
    y_mean: float = 0.0
    y_std: float = 1.0
    input_shape: list = field(default_factory=list)
    channels_last: bool = False
    x_mean: float = 0.0
    x_std: float = 1.0

    @property
    def columns(self) -> list[str]:
        return [c["name"] for c in self.numeric] + [c["name"] for c in self.categorical]

    def to_dict(self) -> dict:
        return dict(self.__dict__)

    @classmethod
    def from_dict(cls, d: dict) -> Encoder:
        return cls(**d)

    # ── features ────────────────────────────────────────────────────────────
    def transform(self, data) -> np.ndarray:
        if self.kind == "tabular" and not isinstance(data, np.ndarray):
            return self._table(data)
        x = np.asarray(data, dtype=np.float32)
        if self.kind == "image" and self.channels_last:
            x = np.transpose(x, (0, 3, 1, 2))
        if self.kind in ("sequence", "image"):
            x = (x - self.x_mean) / (self.x_std or 1.0)
        elif self.kind == "tabular" and self.numeric:
            mu = np.array([c["mean"] for c in self.numeric], dtype=np.float32)
            sd = np.array([c["std"] for c in self.numeric], dtype=np.float32)
            x = (np.nan_to_num(x, nan=0.0) - mu) / sd
        return x.astype(np.float32)

    def _table(self, df) -> np.ndarray:
        import polars as pl
        if not isinstance(df, pl.DataFrame):
            df = pl.from_pandas(df)
        missing = [c for c in self.columns if c not in df.columns]
        if missing:
            raise ValueError(f"Missing input columns: {missing}")
        parts = []
        for c in self.numeric:
            v = df[c["name"]].cast(pl.Float64, strict=False).fill_null(c["mean"]).fill_nan(c["mean"]).to_numpy()
            parts.append(((v - c["mean"]) / c["std"]).reshape(-1, 1))
        for c in self.categorical:
            s = df[c["name"]].cast(pl.Utf8).fill_null("<null>").to_numpy()
            levels = c["levels"]
            idx = {lv: i for i, lv in enumerate(levels)}
            m = np.zeros((len(s), len(levels) + 1), dtype=np.float32)
            for r, val in enumerate(s):
                m[r, idx.get(val, len(levels))] = 1.0
            parts.append(m)
        return np.hstack(parts).astype(np.float32) if parts else np.zeros((df.height, 0), dtype=np.float32)

    # ── targets ─────────────────────────────────────────────────────────────
    def encode_y(self, y) -> np.ndarray:
        y = np.asarray(y)
        if self.task == "classification":
            idx = {c: i for i, c in enumerate(self.classes or [])}
            return np.array([idx[v] for v in y.tolist()], dtype=np.int64)
        return ((y.astype(np.float64) - self.y_mean) / (self.y_std or 1.0)).astype(np.float32)

    def decode_y(self, out: np.ndarray):
        if self.task == "classification":
            return np.array(self.classes, dtype=object)[out]
        return out * (self.y_std or 1.0) + self.y_mean


@dataclass
class Prepared:
    x_train: np.ndarray
    y_train: np.ndarray
    x_val: np.ndarray
    y_val: np.ndarray
    encoder: Encoder
    fingerprint: str
    n_outputs: int

    @property
    def input_shape(self) -> tuple:
        return tuple(self.x_train.shape[1:])


def _task(y: np.ndarray, task: str) -> str:
    if task != "auto":
        return task
    if y.dtype.kind in "OUSb":
        return "classification"
    if y.dtype.kind in "iu" and len(np.unique(y)) <= max(20, int(0.05 * len(y))):
        return "classification"
    if y.dtype.kind == "f" and np.all(np.equal(np.mod(y, 1), 0)) and len(np.unique(y)) <= 20:
        return "classification"
    return "regression"


def _split(n: int, y: np.ndarray, task: str, val_fraction: float, seed: int):
    rng = np.random.default_rng(seed)
    if val_fraction <= 0:
        idx = rng.permutation(n)
        return idx, idx[:0]
    if task == "classification":
        tr: list[int] = []
        va: list[int] = []
        for c in np.unique(y):
            ids = rng.permutation(np.flatnonzero(y == c))
            k = max(1, int(round(len(ids) * val_fraction))) if len(ids) > 1 else 0
            va.extend(ids[:k])
            tr.extend(ids[k:])
        return rng.permutation(np.array(tr, dtype=np.int64)), np.array(va, dtype=np.int64)
    idx = rng.permutation(n)
    k = max(1, int(round(n * val_fraction)))
    return idx[k:], idx[:k]


def prepare(data, target: str | None = None, *, task: str = "auto", val_fraction: float = 0.2, seed: int = 0,
            validation=None) -> Prepared:
    """Split ``data`` into train / validation tensors and learn the encoding from the training part."""
    if isinstance(data, dict):
        x, y = data["x"], data["y"]
    elif isinstance(data, tuple) and len(data) == 2:
        x, y = data
    else:
        x, y = None, None
    if x is None:                                         # a table
        import polars as pl
        df = data if isinstance(data, pl.DataFrame) else pl.from_pandas(data)
        if not target or target not in df.columns:
            raise ValueError("A table needs target= naming one of its columns")
        y = df[target].to_numpy()
        feats = df.drop(target)
        t = _task(y, task)
        enc = Encoder(kind="tabular", task=t, target=target)
        keep = ~_is_missing(y)
        feats, y = feats.filter(pl.Series(keep)), y[keep]
        tr, va = _split(len(y), y, t, val_fraction, seed)
        train_df = feats[tr.tolist()] if len(tr) else feats
        for c, dt in feats.schema.items():
            if dt.is_numeric() and dt != pl.Boolean:
                v = train_df[c].cast(pl.Float64).drop_nulls().drop_nans()
                mu = float(v.mean() or 0.0) if len(v) else 0.0  # type: ignore[arg-type]
                sd = float(v.std() or 1.0) if len(v) > 1 else 1.0  # type: ignore[arg-type]
                enc.numeric.append({"name": c, "mean": mu, "std": sd if sd and sd == sd else 1.0})
            elif dt in (pl.Utf8, pl.Categorical, pl.Boolean, pl.Enum) or dt == pl.String:
                vc = train_df[c].cast(pl.Utf8).fill_null("<null>").value_counts(sort=True)
                enc.categorical.append({"name": c, "levels": [str(r[0]) for r in vc.head(MAX_LEVELS).rows()]})
        if not enc.columns:
            raise ValueError("No usable feature columns (numeric or categorical)")
        X = enc.transform(feats)
        fp_src = feats.hash_rows().sum()
        fingerprint = hashlib.sha256(f"{fp_src}:{feats.shape}:{target}".encode()).hexdigest()[:16]
    else:
        X = np.asarray(x)
        y = np.asarray(y)
        if X.ndim == 2:
            kind = "tabular"
        elif X.ndim == 3:
            kind = "sequence"
        elif X.ndim == 4:
            kind = "image"
        else:
            raise ValueError(f"Can't tell what X of shape {X.shape} is: use (N, F), (N, T, F) or (N, C, H, W)")
        t = _task(y, task)
        enc = Encoder(kind=kind, task=t)
        X = X.astype(np.float32)
        if kind == "image" and X.shape[-1] in (1, 3, 4) and X.shape[1] not in (1, 3, 4):
            enc.channels_last = True
        tr, va = _split(len(y), y, t, val_fraction, seed)
        if kind == "tabular":
            enc.numeric = [{"name": f"x{i}", "mean": float(np.nanmean(X[tr, i])), "std": float(np.nanstd(X[tr, i]) or 1.0)} for i in range(X.shape[1])]
        else:
            enc.x_mean, enc.x_std = float(X[tr].mean()), float(X[tr].std() or 1.0)
        X = enc.transform(X)
        fingerprint = hashlib.sha256(np.ascontiguousarray(X[: min(len(X), 4096)]).tobytes() + str(X.shape).encode()).hexdigest()[:16]
    if t == "classification":
        enc.classes = sorted({v for v in y.tolist()}, key=lambda v: (str(type(v)), v))
        if len(enc.classes) < 2:
            raise ValueError("Classification needs at least two classes")
    else:
        ytr = y[tr].astype(np.float64)
        enc.y_mean, enc.y_std = float(ytr.mean()), float(ytr.std() or 1.0)
    Y = enc.encode_y(y)
    enc.input_shape = list(X.shape[1:])
    if validation is not None:                       # an explicit validation set replaces the split
        vx, vy = (validation["x"], validation["y"]) if isinstance(validation, dict) else (
            validation if isinstance(validation, tuple) else (validation.drop(target), validation[target].to_numpy()))
        return Prepared(X, Y, enc.transform(vx), enc.encode_y(np.asarray(vy)), enc, fingerprint,
                        len(enc.classes or []) if t == "classification" else 1)
    return Prepared(X[tr], Y[tr], X[va], Y[va], enc, fingerprint, len(enc.classes or []) if t == "classification" else 1)


def _is_missing(y: np.ndarray) -> np.ndarray:
    if y.dtype.kind == "f":
        return np.isnan(y)
    return np.array([v is None for v in y.tolist()])
