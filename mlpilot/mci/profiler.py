"""Where does a workflow spend its time, CPU, memory and I/O, and why?

>>> prof = Profiler("churn")
>>> with prof.stage("load"):
...     df = pl.read_parquet("events.parquet")
>>> with prof.stage("features", rows=df.height):
...     X = build_features(df)
>>> print(prof.report().summary())

    stage      wall    share  cpu%   peak RAM   read    written  kind
    load       41.2s   71%    9%     +3.1 GB    18 GB   0        io-bound
    features   12.0s   21%    97%    +0.4 GB    0       0        cpu-bound
    -> "load" takes 71% of the time and is I/O-bound: read only the columns you need (Parquet
       projection), filter at scan time, or cache the result (mlpilot.mci.ComputeCache).

For each stage it measures wall and CPU time, CPU utilisation across cores, the peak resident memory
above the stage's start (sampled in the background), bytes read and written by the process, and peak GPU
memory when PyTorch has CUDA. Each stage is classified (cpu-bound, io-bound, memory-heavy, waiting,
gpu-bound) and the report says what to do about the bottleneck. ``profile_pipeline`` does the same for
each step of an MLPilot ``Pipeline``. ``functions=True`` adds the hottest Python functions of each stage
(cProfile).
"""

from __future__ import annotations

import contextlib
import os
import threading
import time
from dataclasses import dataclass, field

ADVICE = {
    "io-bound": "it is I/O-bound: read only the columns you need (Parquet projection), filter at scan time, use a columnar "
                "format instead of CSV, read files in parallel, or cache the result (mlpilot.mci.ComputeCache)",
    "cpu-bound": "it is CPU-bound: vectorise row-wise Python (Polars expressions instead of apply / map_elements), "
                 "parallelise across cores or a cluster (mlpilot.bigdata.plan), or skip it when its inputs are unchanged "
                 "(mlpilot.mci.ComputeCache)",
    "single-core": "it runs on one core while the others idle: parallelise it (Polars, joblib, mlpilot.bigdata) or use a "
                   "vectorised implementation",
    "memory-heavy": "it is memory-heavy: process it in batches or stream it (mlpilot.bigdata.open_dataset), shrink column "
                    "types (mlpilot.compression.optimize_dtypes), and avoid materialising intermediate copies",
    "waiting": "it mostly waits (network, locks, a remote service, sleeps): add concurrency, batch the requests, or cache "
               "responses",
    "gpu-bound": "it is GPU-bound: use mixed precision, a larger batch if memory allows, or a smaller model",
    "short": "it is too short to classify reliably",
}


@dataclass
class StageStats:
    name: str
    wall_s: float
    cpu_s: float
    cpu_pct: float                 # of all cores
    cores_used: float              # cpu seconds / wall seconds
    peak_rss_delta: int            # bytes above the stage's starting RSS
    read_bytes: int
    write_bytes: int
    gpu_peak: int | None
    rows: int | None
    kind: str
    hot_functions: list = field(default_factory=list)

    @property
    def rows_per_s(self) -> float | None:
        return self.rows / self.wall_s if self.rows and self.wall_s > 0 else None


def _fmt_bytes(n: int | None) -> str:
    if n is None:
        return "–"
    for unit in ("B", "KB", "MB", "GB", "TB"):
        if abs(n) < 1024:
            return f"{n:.0f} {unit}" if unit == "B" else f"{n:.1f} {unit}"
        n /= 1024  # type: ignore[assignment]
    return f"{n:.1f} PB"


@dataclass
class ProfileReport:
    name: str
    stages: list
    total_wall_s: float
    machine: dict

    @property
    def bottleneck(self) -> StageStats | None:
        return max(self.stages, key=lambda s: s.wall_s) if self.stages else None

    def advice(self) -> list[str]:
        out = []
        tot = sum(s.wall_s for s in self.stages) or 1e-9
        for s in sorted(self.stages, key=lambda s: -s.wall_s):
            share = s.wall_s / tot
            if share < 0.15 and s is not self.bottleneck:
                continue
            out.append(f'"{s.name}" takes {share:.0%} of the time and {ADVICE[s.kind]}')
            if s.hot_functions:
                f = s.hot_functions[0]
                out.append(f'  its hottest function is {f["function"]} ({f["cumulative_s"]:.2f}s cumulative, {f["calls"]:,} calls)')
        ram = self.machine.get("total_ram")
        for s in self.stages:
            if ram and s.peak_rss_delta > 0.5 * ram:
                out.append(f'"{s.name}" used {_fmt_bytes(s.peak_rss_delta)}, over half of this machine\'s RAM: {ADVICE["memory-heavy"]}')
        return out

    def summary(self) -> str:
        lines = [f"{self.name}: {self.total_wall_s:.2f}s on {self.machine.get('cpus')} cores",
                 f"{'stage':<22}{'wall':>9}{'share':>7}{'cpu%':>7}{'peak RAM':>11}{'read':>10}{'written':>10}  kind"]
        tot = sum(s.wall_s for s in self.stages) or 1e-9
        for s in self.stages:
            lines.append(f"{s.name[:21]:<22}{s.wall_s:>8.2f}s{s.wall_s / tot:>7.0%}{s.cpu_pct:>6.0f}%{'+' + _fmt_bytes(s.peak_rss_delta):>11}"
                         f"{_fmt_bytes(s.read_bytes):>10}{_fmt_bytes(s.write_bytes):>10}  {s.kind}")
        lines += [f"-> {a}" for a in self.advice()]
        return "\n".join(lines)

    def to_dict(self) -> dict:
        return {"name": self.name, "total_wall_s": self.total_wall_s, "machine": self.machine,
                "stages": [{**s.__dict__, "rows_per_s": s.rows_per_s} for s in self.stages], "advice": self.advice(),
                "bottleneck": self.bottleneck.name if self.bottleneck else None}


class Profiler:
    def __init__(self, name: str = "workflow", *, sample_interval: float = 0.02, functions: bool = False):
        self.name, self.interval, self.functions = name, sample_interval, functions
        self.stages: list[StageStats] = []
        try:
            import psutil
            self._proc = psutil.Process()
            self._total_ram = psutil.virtual_memory().total
        except ImportError:                 # still times stages without psutil
            self._proc, self._total_ram = None, None
        self._cpus = os.cpu_count() or 1
        self._t0 = time.perf_counter()

    def _io(self) -> tuple[int, int]:
        try:
            c = self._proc.io_counters()  # type: ignore[union-attr]
            return int(c.read_bytes), int(c.write_bytes)
        except Exception:  # noqa: BLE001 - not available on this platform
            return 0, 0

    def _rss(self) -> int:
        return int(self._proc.memory_info().rss) if self._proc is not None else 0

    def _cpu(self) -> float:
        if self._proc is not None:
            t = self._proc.cpu_times()
            return float(t.user + t.system)
        return time.process_time()

    @contextlib.contextmanager
    def stage(self, name: str, *, rows: int | None = None):
        cuda = None
        try:
            import torch
            if torch.cuda.is_available():
                cuda = torch.cuda
                cuda.reset_peak_memory_stats()
        except Exception:  # noqa: BLE001 - no torch
            pass
        start_rss = self._rss()
        peak = [start_rss]
        stop = threading.Event()

        def sample():
            while not stop.wait(self.interval):
                peak[0] = max(peak[0], self._rss())
        th = threading.Thread(target=sample, daemon=True)
        th.start()
        r0, w0 = self._io()
        c0, t0 = self._cpu(), time.perf_counter()
        prof = None
        if self.functions:
            import cProfile
            prof = cProfile.Profile()
            prof.enable()
        try:
            yield self
        finally:
            if prof is not None:
                prof.disable()
            wall = time.perf_counter() - t0
            cpu = self._cpu() - c0
            stop.set()
            th.join()
            peak[0] = max(peak[0], self._rss())
            r1, w1 = self._io()
            gpu_peak = int(cuda.max_memory_allocated()) if cuda is not None else None
            cores = cpu / wall if wall > 0 else 0.0
            delta = max(0, peak[0] - start_rss)
            read, wrote = max(0, r1 - r0), max(0, w1 - w0)
            kind = self._classify(wall, cores, delta, read + wrote, gpu_peak)
            hot = _hot(prof) if prof is not None else []
            self.stages.append(StageStats(name, round(wall, 6), round(cpu, 6), round(100 * cores / self._cpus, 1), round(cores, 2),
                                          delta, read, wrote, gpu_peak, rows, kind, hot))

    def _classify(self, wall: float, cores: float, rss_delta: int, io: int, gpu_peak: int | None) -> str:
        if wall < 0.05:
            return "short"
        if self._total_ram and rss_delta > 0.3 * self._total_ram:
            return "memory-heavy"
        if gpu_peak and cores < 0.6:
            return "gpu-bound"
        if wall > 0 and io / wall > 50e6 and cores < 0.8:
            return "io-bound"
        if cores >= 0.8:
            return "cpu-bound" if cores >= 1.5 or self._cpus == 1 else "single-core"
        return "io-bound" if io > 1e6 else "waiting"

    def wrap(self, fn=None, *, name: str | None = None):
        """Decorator: profile every call of ``fn`` as a stage."""
        def deco(f):
            import functools

            @functools.wraps(f)
            def inner(*a, **kw):
                with self.stage(name or f.__name__):
                    return f(*a, **kw)
            return inner
        return deco(fn) if fn is not None else deco

    def report(self) -> ProfileReport:
        from ..bigdata.memory import resources
        try:
            res = resources(gpus=False)
        except Exception:  # noqa: BLE001
            res = {"cpus": self._cpus}
        return ProfileReport(self.name, list(self.stages), round(time.perf_counter() - self._t0, 4), res)


def _hot(prof, n: int = 5) -> list[dict]:
    import pstats
    st = pstats.Stats(prof)
    rows = []
    for (fname, line, func), (cc, nc, tt, ct, _) in st.stats.items():  # type: ignore[attr-defined]
        rows.append({"function": f"{func} ({os.path.basename(fname)}:{line})", "calls": nc, "own_s": round(tt, 4), "cumulative_s": round(ct, 4)})
    rows.sort(key=lambda r: -r["own_s"])
    return rows[:n]


def profile_pipeline(pipeline, df, *, mode: str = "fit", functions: bool = False) -> tuple[object, ProfileReport]:
    """Run an MLPilot ``Pipeline`` (``fit`` or ``transform``) with one profiled stage per step."""
    import polars as pl
    if not isinstance(df, pl.DataFrame):
        df = pl.from_pandas(df)
    from ..core.pipeline import _now, _schema
    prof = Profiler(f"pipeline {getattr(pipeline, 'name', '')}".strip(), functions=functions)
    input_schema = _schema(df)
    target = pipeline.target if pipeline.target and pipeline.target in df.columns else None
    if mode == "transform" and not pipeline.is_fitted:
        raise ValueError("transform needs a fitted pipeline")
    for i, step in enumerate(pipeline.steps, 1):
        if mode == "transform" and step.fit_only:
            continue
        step._pipeline_target = pipeline.target
        with prof.stage(f"{i}. {step.label}", rows=df.height):
            df = pipeline._apply(step, df, mode, target)
    if mode == "fit":
        pipeline.input_schema_, pipeline.output_schema_, pipeline.fitted_at_ = input_schema, _schema(df), _now()
    return df, prof.report()
