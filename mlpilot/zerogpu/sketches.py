"""Memory-bounded, mergeable sketches: the statistics that let MLPilot look at 100 GB with a few MB of RAM.

* :class:`HyperLogLog` - approximate distinct count (cardinality) in ``2**p`` bytes; ~``1.04 / sqrt(2**p)`` error.
* :class:`KLLQuantiles` - approximate quantiles (median, p99, histogram edges) in ``O(k log(n/k))`` values.
* :class:`BloomFilter` - duplicate detection in a fixed number of bits at a chosen false-positive rate.
* :func:`hash_series` / :func:`hash_rows` - 64-bit hashes of values or whole rows (Polars, vectorised).

Each sketch runs in the Rust core (``mlpilot._rustcore``, GIL released) when it is built, else in the
pure-NumPy implementation below: same algorithm, same byte layout, so a sketch serialised by one can be
loaded by the other. ``merge`` combines sketches built on different partitions or workers, and every
sketch pickles (it travels to and from worker processes).
"""

from __future__ import annotations

import math
import struct
from typing import Any

import numpy as np
import polars as pl

try:                                    # the Rust core, when built with the sketches
    from .. import _rustcore as _rc
    _RUST = all(hasattr(_rc, n) for n in ("HyperLogLog", "KllSketch", "BloomFilter", "hash_buckets", "hash_strings"))
except ImportError:                     # pragma: no cover - source checkout without the extension
    _rc, _RUST = None, False  # type: ignore[assignment]

_M1, _M2 = np.uint64(0xBF58476D1CE4E5B9), np.uint64(0x94D049BB133111EB)
_MASK = (1 << 64) - 1


def backend() -> str:
    """``"rust"`` when the compiled sketches are available, else ``"numpy"``."""
    return "rust" if _RUST else "numpy"


def mix64(h: np.ndarray) -> np.ndarray:
    """splitmix64 finaliser (vectorised, wraps modulo 2**64) - identical to the Rust ``mix64``."""
    z = np.asarray(h, dtype=np.uint64).copy()
    with np.errstate(over="ignore"):
        z = (z ^ (z >> np.uint64(30))) * _M1
        z = (z ^ (z >> np.uint64(27))) * _M2
    return z ^ (z >> np.uint64(31))


def _u64(a) -> np.ndarray:
    return np.ascontiguousarray(np.asarray(a, dtype=np.uint64))


def hash_series(s: pl.Series) -> np.ndarray:
    """64-bit hashes of a column's non-null values (Polars' hash with a fixed seed: consistent within one
    process and Polars version - right for sketches; use :func:`hash_strings` for anything persisted)."""
    return _u64(s.drop_nulls().hash(seed=0).to_numpy())


def hash_rows(df: pl.DataFrame) -> np.ndarray:
    """One 64-bit hash per row over every column (nulls included) - the key for duplicate detection and the
    deterministic holdout split."""
    return _u64(df.hash_rows(seed=0).to_numpy())


_FNV_OFFSET, _FNV_PRIME = 0xCBF29CE484222325, 0x100000001B3


def _fnv1a(b: bytes) -> int:
    h = _FNV_OFFSET
    for x in b:
        h = ((h ^ x) * _FNV_PRIME) & _MASK
    return h


def hash_strings(s: pl.Series) -> np.ndarray:
    """Stable 64-bit hashes (FNV-1a + splitmix64) of a column's non-null values as UTF-8 strings: identical on
    every platform, Polars version and run, so hashed features saved in a model stay valid."""
    import pyarrow as pa
    import pyarrow.compute as pc
    v = s.drop_nulls().cast(pl.String)
    if not v.len():
        return np.zeros(0, dtype=np.uint64)
    if _RUST:
        arr = v.to_arrow()
        if isinstance(arr, pa.ChunkedArray):
            arr = arr.combine_chunks()
        arr = pc.cast(arr, pa.large_string())
        bufs = arr.buffers()
        offsets = np.frombuffer(bufs[1], dtype=np.int64)
        data = np.frombuffer(bufs[2], dtype=np.uint8) if bufs[2] is not None else np.zeros(1, dtype=np.uint8)
        out = _rc.hash_strings(np.ascontiguousarray(offsets), np.ascontiguousarray(data), int(arr.offset), len(arr))
        return np.frombuffer(bytes(out), dtype="<u8").astype(np.uint64)
    return mix64(np.array([_fnv1a(x.encode("utf-8")) for x in v.to_list()], dtype=np.uint64))


def _leading_zeros(w: np.ndarray) -> np.ndarray:
    lz = np.zeros(w.shape, dtype=np.int64)
    x = w.copy()
    for s in (32, 16, 8, 4, 2, 1):
        m = (x >> np.uint64(64 - s)) == 0
        lz[m] += s
        x[m] <<= np.uint64(s)
    return lz


# ---------------------------------------------------------------------------------------------- HyperLogLog
class _PyHLL:
    def __init__(self, p: int = 14):
        if not 4 <= p <= 18:
            raise ValueError("p must be between 4 and 18")
        self.p, self.registers = p, np.zeros(1 << p, dtype=np.uint8)

    def update(self, hashes):
        h = mix64(_u64(hashes))
        if not h.size:
            return
        p = np.uint64(self.p)
        idx = (h >> np.uint64(64 - self.p)).astype(np.int64)
        w = (h << p) | np.uint64(1 << (self.p - 1))
        rank = (_leading_zeros(w) + 1).astype(np.uint8)
        np.maximum.at(self.registers, idx, rank)

    def merge(self, other):
        if other.p != self.p:
            raise ValueError("can't merge sketches with different precision")
        np.maximum(self.registers, other.registers, out=self.registers)

    def estimate(self) -> float:
        m = float(len(self.registers))
        alpha = {16: 0.673, 32: 0.697, 64: 0.709}.get(len(self.registers), 0.7213 / (1.0 + 1.079 / m))
        s = float(np.sum(np.power(2.0, -self.registers.astype(np.float64))))
        zeros = int(np.count_nonzero(self.registers == 0))
        raw = alpha * m * m / s
        return m * math.log(m / zeros) if raw <= 2.5 * m and zeros else raw

    @property
    def memory_bytes(self) -> int:
        return len(self.registers)

    def to_bytes(self) -> bytes:
        return b"HLL1" + struct.pack("<I", self.p) + self.registers.tobytes()

    @staticmethod
    def from_bytes(data: bytes) -> _PyHLL:
        if data[:4] != b"HLL1":
            raise ValueError("not a HyperLogLog sketch")
        (p,) = struct.unpack("<I", data[4:8])
        out = _PyHLL(p)
        regs = np.frombuffer(data[8:], dtype=np.uint8)
        if len(regs) != 1 << p:
            raise ValueError("corrupt HyperLogLog sketch")
        out.registers = regs.copy()
        return out


class HyperLogLog:
    """Approximate distinct count. ``HyperLogLog(p=14)`` uses 16 KB whatever the data size (~0.8 % error)."""

    def __init__(self, p: int = 14, *, _impl: Any = None):
        self._impl = _impl if _impl is not None else (_rc.HyperLogLog(p) if _RUST else _PyHLL(p))

    def update(self, hashes) -> HyperLogLog:
        self._impl.update(_u64(hashes))
        return self

    def update_series(self, s: pl.Series) -> HyperLogLog:
        return self.update(hash_series(s))

    def merge(self, other: HyperLogLog) -> HyperLogLog:
        o = other._impl
        if type(o) is not type(self._impl):
            o = type(self._impl).from_bytes(bytes(other.to_bytes()))
        self._impl.merge(o)  # type: ignore[arg-type]
        return self

    def estimate(self) -> float:
        return float(self._impl.estimate())

    @property
    def memory_bytes(self) -> int:
        return int(self._impl.memory_bytes)

    @property
    def relative_error(self) -> float:
        return 1.04 / math.sqrt(self.memory_bytes)

    def to_bytes(self) -> bytes:
        return bytes(self._impl.to_bytes())

    @classmethod
    def from_bytes(cls, data: bytes) -> HyperLogLog:
        return cls(_impl=_rc.HyperLogLog.from_bytes(data) if _RUST else _PyHLL.from_bytes(data))

    def __getstate__(self):
        return self.to_bytes()

    def __setstate__(self, state):
        self._impl = (_rc.HyperLogLog.from_bytes(state) if _RUST else _PyHLL.from_bytes(state))


# ---------------------------------------------------------------------------------------------- KLL quantiles
class _PyKLL:
    def __init__(self, k: int = 200, seed: int = 0):
        if k < 8:
            raise ValueError("k must be at least 8")
        self.k, self.rng = k, (seed or 0x9E3779B97F4A7C15) & _MASK
        self.n, self.min, self.max = 0, math.inf, -math.inf
        self.levels: list = [np.empty(0)]

    def _bit(self) -> int:
        x = self.rng
        x ^= x >> 12
        x ^= (x << 25) & _MASK
        x ^= x >> 27
        self.rng = x
        return ((x * 0x2545F4914F6CDD1D) & _MASK) >> 63

    def _cap(self, level: int) -> int:
        c = float(self.k)
        for _ in range(len(self.levels) - 1 - level):
            c *= 2.0 / 3.0
        return max(2, math.floor(c))

    def _compress(self):
        while sum(len(lv) for lv in self.levels) > sum(self._cap(i) for i in range(len(self.levels))):
            h = next((i for i in range(len(self.levels)) if len(self.levels[i]) >= self._cap(i)), None)
            if h is None:
                break
            if h + 1 == len(self.levels):
                self.levels.append(np.empty(0))
            items = np.sort(self.levels[h], kind="stable")
            start = 1 if len(items) % 2 else 0
            keep = items[:start]
            promoted = items[start:][self._bit()::2]
            self.levels[h] = keep
            self.levels[h + 1] = np.concatenate([self.levels[h + 1], promoted])

    def update(self, values):
        v = np.asarray(values, dtype=np.float64)
        v = v[~np.isnan(v)]
        if not v.size:
            return
        self.n += int(v.size)
        self.min, self.max = min(self.min, float(v.min())), max(self.max, float(v.max()))
        self.levels[0] = np.concatenate([self.levels[0], v])
        self._compress()

    def merge(self, other):
        if other.k != self.k:
            raise ValueError("can't merge sketches with different k")
        while len(self.levels) < len(other.levels):
            self.levels.append(np.empty(0))
        for i, lv in enumerate(other.levels):
            self.levels[i] = np.concatenate([self.levels[i], np.asarray(lv, dtype=np.float64)])
        self.n += other.n
        self.min, self.max = min(self.min, other.min), max(self.max, other.max)
        self._compress()

    def quantiles(self, qs):
        if not self.n:
            return [math.nan] * len(qs)
        vals = np.concatenate(self.levels)
        weights = np.concatenate([np.full(len(lv), 1 << i, dtype=np.int64) for i, lv in enumerate(self.levels)])
        order = np.argsort(vals, kind="stable")
        vals, cum = vals[order], np.cumsum(weights[order])
        out = []
        for q in qs:
            if q <= 0:
                out.append(self.min)
            elif q >= 1:
                out.append(self.max)
            else:
                i = int(np.searchsorted(cum.astype(np.float64), q * float(cum[-1]), side="left"))
                out.append(float(vals[min(i, len(vals) - 1)]))
        return out

    @property
    def count(self) -> int:
        return self.n

    @property
    def retained(self) -> int:
        return sum(len(lv) for lv in self.levels)

    def to_bytes(self) -> bytes:
        out = [b"KLL1", struct.pack("<IQQddI", self.k, self.rng, self.n, self.min, self.max, len(self.levels))]
        for lv in self.levels:
            out.append(struct.pack("<I", len(lv)))
            out.append(np.asarray(lv, dtype="<f8").tobytes())
        return b"".join(out)

    @staticmethod
    def from_bytes(data: bytes) -> _PyKLL:
        if data[:4] != b"KLL1":
            raise ValueError("not a KLL sketch")
        k, rng, n, lo, hi, nl = struct.unpack("<IQQddI", data[4:44])
        out = _PyKLL(k)
        out.rng, out.n, out.min, out.max, out.levels = rng, n, lo, hi, []
        o = 44
        for _ in range(nl):
            (ln,) = struct.unpack("<I", data[o:o + 4])
            o += 4
            out.levels.append(np.frombuffer(data[o:o + 8 * ln], dtype="<f8").astype(np.float64))
            o += 8 * ln
        return out


class KLLQuantiles:
    """Approximate quantiles over a stream: ``KLLQuantiles(k=200)`` keeps a few thousand values for any n
    (rank error about 1.7 / k)."""

    def __init__(self, k: int = 200, seed: int = 0, *, _impl: Any = None):
        self._impl = _impl if _impl is not None else (_rc.KllSketch(k, seed) if _RUST else _PyKLL(k, seed))

    def update(self, values) -> KLLQuantiles:
        self._impl.update(np.ascontiguousarray(np.asarray(values, dtype=np.float64)))
        return self

    def merge(self, other: KLLQuantiles) -> KLLQuantiles:
        o = other._impl
        if type(o) is not type(self._impl):
            o = type(self._impl).from_bytes(bytes(other.to_bytes()))
        self._impl.merge(o)  # type: ignore[arg-type]
        return self

    def quantiles(self, qs) -> list:
        return [float(x) for x in self._impl.quantiles([float(q) for q in qs])]

    def quantile(self, q: float) -> float:
        return self.quantiles([q])[0]

    @property
    def count(self) -> int:
        return int(self._impl.count)

    @property
    def retained(self) -> int:
        return int(self._impl.retained)

    @property
    def memory_bytes(self) -> int:
        return 8 * self.retained

    def to_bytes(self) -> bytes:
        return bytes(self._impl.to_bytes())

    @classmethod
    def from_bytes(cls, data: bytes) -> KLLQuantiles:
        return cls(_impl=_rc.KllSketch.from_bytes(data) if _RUST else _PyKLL.from_bytes(data))

    def __getstate__(self):
        return self.to_bytes()

    def __setstate__(self, state):
        self._impl = _rc.KllSketch.from_bytes(state) if _RUST else _PyKLL.from_bytes(state)


# ---------------------------------------------------------------------------------------------- Bloom filter
class _PyBloom:
    def __init__(self, capacity: int, fp_rate: float = 0.001):
        if capacity <= 0 or not 0 < fp_rate < 0.5:
            raise ValueError("capacity must be > 0 and 0 < fp_rate < 0.5")
        m_bits = math.ceil(-capacity * math.log(fp_rate) / (math.log(2) ** 2))
        words = max(1, -(-m_bits // 64))
        self.m = words * 64
        self.k = int(min(16, max(1, round(self.m / capacity * math.log(2)))))
        self.words = np.zeros(words, dtype=np.uint64)
        self.inserted = 0

    def insert(self, hashes) -> bytes:
        # Vectorised: bits set by earlier batches, plus exact repeats inside this batch. (The Rust version is
        # sequential, so it can also report a false positive between two different rows of one batch.)
        z = mix64(_u64(hashes))
        if not z.size:
            return b""
        h1 = (z & np.uint64(0xFFFFFFFF))[:, None]
        h2 = ((z >> np.uint64(32)) | np.uint64(1))[:, None]
        with np.errstate(over="ignore"):
            pos = (h1 + np.arange(self.k, dtype=np.uint64)[None, :] * h2) % np.uint64(self.m)
        w, bit = (pos >> np.uint64(6)).astype(np.int64), pos & np.uint64(63)
        prior = np.all(((self.words[w] >> bit) & np.uint64(1)) == 1, axis=1)
        first = np.zeros(len(z), dtype=bool)
        first[np.unique(z, return_index=True)[1]] = True
        flags = prior | ~first
        np.bitwise_or.at(self.words, w.ravel(), np.uint64(1) << bit.ravel())
        self.inserted += int(np.count_nonzero(~flags))
        return flags.astype(np.uint8).tobytes()

    def merge(self, other):
        if other.m != self.m or other.k != self.k:
            raise ValueError("can't merge filters of different shapes")
        self.words |= other.words
        self.inserted += other.inserted

    @property
    def bits(self) -> int:
        return self.m

    @property
    def hashes(self) -> int:
        return self.k

    @property
    def memory_bytes(self) -> int:
        return int(self.words.nbytes)

    def to_bytes(self) -> bytes:
        return b"BLM1" + struct.pack("<QIQ", self.m, self.k, self.inserted) + self.words.astype("<u8").tobytes()

    @staticmethod
    def from_bytes(data: bytes) -> _PyBloom:
        if data[:4] != b"BLM1":
            raise ValueError("not a Bloom filter")
        m, k, inserted = struct.unpack("<QIQ", data[4:24])
        out = _PyBloom.__new__(_PyBloom)
        out.m, out.k, out.inserted = m, k, inserted
        out.words = np.frombuffer(data[24:], dtype="<u8").astype(np.uint64)
        return out


class BloomFilter:
    """``BloomFilter(capacity=100_000_000, fp_rate=0.001)``: "seen this row before?" in ~180 MB for 100 M rows.
    ``insert(hashes)`` returns a boolean array, True where the row was (probably) already seen."""

    def __init__(self, capacity: int, fp_rate: float = 0.001, *, _impl: Any = None):
        self._impl = _impl if _impl is not None else (_rc.BloomFilter(int(capacity), float(fp_rate)) if _RUST
                                                      else _PyBloom(int(capacity), float(fp_rate)))
        self.fp_rate = fp_rate

    @staticmethod
    def bytes_for(capacity: int, fp_rate: float = 0.001) -> int:
        return math.ceil(-capacity * math.log(fp_rate) / (math.log(2) ** 2) / 8)

    def insert(self, hashes) -> np.ndarray:
        return np.frombuffer(bytes(self._impl.insert(_u64(hashes))), dtype=np.uint8).astype(bool)

    def merge(self, other: BloomFilter) -> BloomFilter:
        o = other._impl
        if type(o) is not type(self._impl):
            o = type(self._impl).from_bytes(bytes(other.to_bytes()))
        self._impl.merge(o)  # type: ignore[arg-type]
        return self

    @property
    def memory_bytes(self) -> int:
        return int(self._impl.memory_bytes)

    @property
    def inserted(self) -> int:
        return int(self._impl.inserted)

    def to_bytes(self) -> bytes:
        return bytes(self._impl.to_bytes())

    @classmethod
    def from_bytes(cls, data: bytes) -> BloomFilter:
        return cls(0, _impl=_rc.BloomFilter.from_bytes(data) if _RUST else _PyBloom.from_bytes(data))

    def __getstate__(self):
        return {"b": self.to_bytes(), "fp": self.fp_rate}

    def __setstate__(self, state):
        self.fp_rate = state["fp"]
        self._impl = _rc.BloomFilter.from_bytes(state["b"]) if _RUST else _PyBloom.from_bytes(state["b"])


def hash_buckets(hashes, buckets: int) -> tuple:
    """The hashing trick: (bucket index, sign +-1) per 64-bit hash, for high-cardinality categories."""
    h = _u64(hashes)
    if _RUST:
        idx, sign = _rc.hash_buckets(h, int(buckets))
        return (np.frombuffer(bytes(idx), dtype="<u8").astype(np.int64),
                np.where(np.frombuffer(bytes(sign), dtype=np.uint8) == 1, -1.0, 1.0))
    z = mix64(h)
    return (z % np.uint64(buckets)).astype(np.int64), np.where((z >> np.uint64(63)) == 1, -1.0, 1.0)


__all__ = [
    "BloomFilter",
    "HyperLogLog",
    "KLLQuantiles",
    "backend",
    "hash_buckets",
    "hash_rows",
    "hash_series",
    "hash_strings",
    "mix64",
]
