"""Reproducible scale benchmarks: prove (or disprove) a size claim on your hardware.

``generate(path, size="1GB", kind="tabular" | "csv" | "text" | "images" | "audio")`` writes a synthetic
dataset of about that size (seeded, so every run is identical). ``run_benchmark(...)`` runs a workload
across back-ends and worker counts and records, per run:

execution time, peak RAM (process RSS sampled), CPU utilization, storage throughput (GB/s read),
rows / s, cost per GB (``cost_per_core_hour=``), recovery time after an injected worker failure, scaling
efficiency vs the smallest worker count, and **correctness against a single-node reference** (an
order-independent checksum of the output).

Sizes from 1 GB to 1 TB are a matter of ``size=`` and disk space; the numbers that matter are the ones
you measure on the target infrastructure - the suite makes that measurement repeatable.
"""

from __future__ import annotations

import shutil
import threading
import time
from pathlib import Path

import numpy as np
import polars as pl

from .memory import format_size, parse_size


def generate(path, *, size="1GB", kind: str = "tabular", file_size="128MB", seed: int = 0) -> dict:
    """A synthetic dataset of about ``size``; returns ``{"path", "files", "bytes"}``."""
    path = Path(path)
    path.mkdir(parents=True, exist_ok=True)
    target, per = parse_size(size), parse_size(file_size)
    rng = np.random.default_rng(seed)
    written, i = 0, 0
    bpr = 60.0 if kind == "tabular" else 70.0       # bytes per row on disk: a first guess, then measured
    while written < target:
        if kind in ("tabular", "csv"):
            rows = max(1000, int(min(per, target - written) / bpr))
            df = pl.DataFrame({"id": np.arange(i * 10_000_000, i * 10_000_000 + rows), "group": rng.integers(0, 1000, rows),
                               "category": rng.choice(["a", "b", "c", "d"], rows), "x": rng.normal(size=rows),
                               "y": rng.gamma(2, 2, rows), "flag": rng.random(rows) < 0.1})
            f = path / (f"part-{i:05d}.parquet" if kind == "tabular" else f"part-{i:05d}.csv")
            df.write_parquet(f, row_group_size=200_000) if kind == "tabular" else df.write_csv(f)
            bpr = max(1.0, f.stat().st_size / rows)
        elif kind == "text":
            words = np.array("data science model pipeline cluster storage worker partition stream batch".split())
            n = max(100, int(min(per, target - written) / 400))
            docs = [" ".join(rng.choice(words, int(rng.integers(20, 80)))) for _ in range(n)]
            f = path / f"docs-{i:05d}.parquet"
            pl.DataFrame({"id": np.arange(n), "text": docs}).write_parquet(f)
        elif kind == "images":
            from PIL import Image
            f = path / f"img-{i:06d}.png"
            Image.fromarray(rng.integers(0, 255, (256, 256, 3), dtype=np.uint8)).save(f)
        elif kind == "audio":
            from scipy.io import wavfile
            f = path / f"clip-{i:06d}.wav"
            t = np.arange(16000 * 5) / 16000
            wavfile.write(f, 16000, (0.3 * np.sin(2 * np.pi * rng.uniform(100, 1000) * t) * 32767).astype(np.int16))
        else:
            raise ValueError("kind must be tabular, csv, text, images or audio")
        written += f.stat().st_size
        i += 1
    return {"path": str(path), "files": i, "bytes": written}


def checksum(df: pl.DataFrame) -> str:
    """Order-independent checksum of a result (compare distributed output with a single-node reference)."""
    if not df.height:
        return "empty"
    cols = sorted(df.columns)
    return f"{df.height}:{int(df.select(cols).hash_rows(seed=0).cast(pl.UInt64).sum())}"


class _Peak:
    def __init__(self):
        self.peak, self.cpu = 0, []
        self._stop = threading.Event()

    def __enter__(self):
        try:
            import psutil
            proc = psutil.Process()

            def loop():
                psutil.cpu_percent(None)
                while not self._stop.wait(0.2):
                    rss = proc.memory_info().rss + sum(c.memory_info().rss for c in proc.children(recursive=True))
                    self.peak = max(self.peak, rss)
                    self.cpu.append(psutil.cpu_percent(None))
            self._t = threading.Thread(target=loop, daemon=True)
            self._t.start()
        except ImportError:
            pass
        return self

    def __exit__(self, *exc):
        self._stop.set()


def _workload_fn(name: str):
    def enrich(df):
        return df.with_columns((pl.col("x") * 2 + pl.col("y")).alias("z")).filter(pl.col("flag").not_())
    return {"enrich": enrich}[name]


def run_benchmark(dataset_path, *, backends=("local",), workers=(1, 2, 4), workload: str = "enrich", out_dir="bench_out",
                  inject_failure: bool = False, cost_per_core_hour: float | None = None, partition_size="64MB") -> pl.DataFrame:
    """Run a workload over ``dataset_path`` for each back-end x worker count; one row of measurements per run."""
    from .dataset import open_dataset
    from .jobs import Job, JobFailed, job_output
    ds = open_dataset(dataset_path)
    fn = _workload_fn(workload)
    rows = []
    reference = None
    base_time: dict = {}
    for backend in backends:
        for w in workers:
            out = Path(out_dir) / f"{backend}-{w}"
            shutil.rmtree(out, ignore_errors=True)
            with _Peak() as pk:
                t0 = time.perf_counter()
                recovery = None
                if inject_failure:
                    flag = out.parent / f"fail-{backend}-{w}"
                    flag.parent.mkdir(parents=True, exist_ok=True)
                    flag.write_text("1")
                    failing = _FailOnce(fn, str(flag))
                    try:
                        Job("bench", ds, failing, str(out), backend=backend, workers=w, partition_size=partition_size, retries=0).run()
                    except JobFailed:
                        pass
                    flag.unlink(missing_ok=True)
                    r0 = time.perf_counter()
                    rep = Job("bench", ds, fn, str(out), backend=backend, workers=w, partition_size=partition_size).run()
                    recovery = round(time.perf_counter() - r0, 3)
                else:
                    rep = Job("bench", ds, fn, str(out), backend=backend, workers=w, partition_size=partition_size).run()
                elapsed = time.perf_counter() - t0
            result = job_output(str(out)).collect()
            cs = checksum(result)
            if reference is None:
                reference = cs
            base = base_time.setdefault(backend, (w, elapsed))
            gb = ds.total_bytes / 1e9
            rows.append({"backend": backend, "workers": w, "seconds": round(elapsed, 3), "rows": rep.rows_in,
                         "rows_per_s": round(rep.rows_in / elapsed, 1), "read_gb_per_s": round(gb / elapsed, 4),
                         "peak_ram": format_size(pk.peak) if pk.peak else None, "cpu_avg_pct": round(float(np.mean(pk.cpu)), 1) if pk.cpu else None,
                         "scaling_efficiency": round(base[1] / elapsed / (w / base[0]), 3),
                         "recovery_s": recovery, "correct": cs == reference,
                         "cost_per_gb": round(elapsed / 3600 * w * cost_per_core_hour / gb, 6) if cost_per_core_hour and gb else None})
    return pl.DataFrame(rows)


class _FailOnce:
    """Fails partitions while a flag file exists (simulates losing workers mid-job)."""

    def __init__(self, fn, flag: str):
        self.fn, self.flag = fn, flag
        self.calls = 0

    def __call__(self, df):
        self.calls += 1
        if Path(self.flag).exists() and self.calls > 1:
            raise RuntimeError("injected worker failure")
        return self.fn(df)
