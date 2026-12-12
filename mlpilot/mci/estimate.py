"""Predictive compute: how long, how much memory, how much storage, what it costs, whether it will run out
of memory, and how good the model will be, before the real job starts.

>>> estimate_frame("events/*.parquet")            # rows, in-memory size, does it fit, stream or distribute?
>>> estimate_training(df, spec, target="churn")   # time per epoch, peak RAM / VRAM, OOM risk, batch that fits, cost
>>> lc = learning_curve(fit, df, target="churn")  # pilot fits on growing samples -> expected metric at full size
>>> lc.predict(len(df)), lc.rows_for(0.88)

Nothing is guessed from rules of thumb when it can be measured: file metadata and a sample read give
memory, a few real training steps on the target device give time and activation memory, and pilot fits
give the quality trend. Every estimate lists its assumptions, and ranges are given where the method is
uncertain (early stopping, extrapolation).
"""

from __future__ import annotations

import glob
import math
import os
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np


def price_per_hour(*, cpus: float = 0, ram_gb: float = 0, gpus: int = 0) -> float:
    """List-price estimate (USD / hour); override with AC_PRICE_VCPU, AC_PRICE_GB, AC_PRICE_GPU."""
    return (cpus * float(os.environ.get("AC_PRICE_VCPU", os.environ.get("AC_HUB_PRICE_VCPU", "0.0425")))
            + ram_gb * float(os.environ.get("AC_PRICE_GB", os.environ.get("AC_HUB_PRICE_GB", "0.0047")))
            + gpus * float(os.environ.get("AC_PRICE_GPU", os.environ.get("AC_HUB_PRICE_GPU", "0.526"))))


def _machine() -> dict:
    from ..bigdata.memory import resources
    try:
        r = resources(gpus=True)
    except Exception:  # noqa: BLE001
        r = {"cpus": os.cpu_count() or 1}
    return r


# ── data ──────────────────────────────────────────────────────────────────────
@dataclass
class FrameEstimate:
    rows: int
    columns: int
    disk_bytes: int
    memory_bytes: int
    working_set_bytes: int          # memory to transform it (copies, joins): memory x factor
    available_ram: int
    fits: bool
    recommendation: str             # in-memory | stream | distributed
    dtype_savings: float | None     # fraction of memory optimize_dtypes would save (on a sample)
    assumptions: list = field(default_factory=list)

    def summary(self) -> str:
        gb = 1024 ** 3
        s = (f"{self.rows:,} rows x {self.columns} columns: {self.disk_bytes / gb:.2f} GB on disk, ~{self.memory_bytes / gb:.2f} GB in memory, "
             f"~{self.working_set_bytes / gb:.2f} GB to transform ({self.available_ram / gb:.1f} GB available) -> {self.recommendation}")
        if self.dtype_savings:
            s += f"; smaller column types would save ~{self.dtype_savings:.0%}"
        return s


def _files(source) -> list[Path]:
    p = str(source)
    if any(ch in p for ch in "*?["):
        return [Path(f) for f in sorted(glob.glob(p, recursive=True)) if os.path.isfile(f)]
    path = Path(p)
    if path.is_dir():
        return [f for f in sorted(path.rglob("*")) if f.is_file() and f.suffix.lower() in (".parquet", ".csv", ".tsv", ".json", ".ndjson", ".jsonl")]
    return [path]


def estimate_frame(source, *, sample_rows: int = 20_000, working_factor: float = 3.0) -> FrameEstimate:
    """Size of a table in memory and how to process it. ``source``: a DataFrame, a file, a directory or a glob."""
    import polars as pl
    notes = []
    avail = int(_machine().get("available_ram") or 0)
    if isinstance(source, pl.DataFrame):
        rows, cols, mem, disk = source.height, source.width, int(source.estimated_size()), 0
        sample = source.head(sample_rows)
    else:
        files = _files(source)
        if not files:
            raise FileNotFoundError(f"No data files at {source}")
        disk = sum(f.stat().st_size for f in files)
        pq = [f for f in files if f.suffix.lower() == ".parquet"]
        rows, uncompressed = 0, 0
        if pq:
            import pyarrow.parquet as papq
            for f in pq:
                md = papq.ParquetFile(f).metadata
                rows += md.num_rows
                uncompressed += sum(md.row_group(i).total_byte_size for i in range(md.num_row_groups))
            sample = pl.read_parquet(pq[0]).head(sample_rows)
            notes.append("rows and sizes from Parquet metadata")
        other = [f for f in files if f.suffix.lower() != ".parquet"]
        mem_other = 0
        if other:
            f0 = other[0]
            if f0.suffix.lower() in (".csv", ".tsv"):
                smp = pl.scan_csv(f0, separator="\t" if f0.suffix.lower() == ".tsv" else ",").head(sample_rows).collect()
            else:
                smp = pl.scan_ndjson(f0).head(sample_rows).collect()
            with open(f0, "rb") as fh:
                head = fh.read(4 * 1024 * 1024)
            lines = max(1, head.count(b"\n"))
            bytes_per_line = len(head) / lines
            other_rows = int(sum(f.stat().st_size for f in other) / bytes_per_line)
            rows += other_rows
            per_row_mem = smp.estimated_size() / max(1, smp.height)
            mem_other = int(per_row_mem * other_rows)
            sample = smp if not pq else sample
            notes.append(f"text-file rows extrapolated from {bytes_per_line:.0f} bytes per line in the first 4 MB")
        if pq and other:
            mem = int(uncompressed * 1.1 + mem_other)
        elif pq:
            mem = int(uncompressed * 1.1)                      # decoded columns are about the uncompressed size
        else:
            mem = mem_other
        cols = sample.width
    working = int(mem * working_factor)
    fits = avail == 0 or working < 0.8 * avail
    if fits:
        rec = "in-memory"
    elif mem < 0.8 * avail:
        rec = "stream"
        notes.append("the data fits but transforming it in memory may not: stream it in batches (mlpilot.bigdata.open_dataset)")
    else:
        rec = "distributed" if mem > 4 * avail else "stream"
    savings = None
    try:
        from ..compression import optimize_dtypes
        small, _ = optimize_dtypes(sample)
        if sample.estimated_size():
            savings = round(1 - small.estimated_size() / sample.estimated_size(), 3)
    except Exception:  # noqa: BLE001 - not worth failing the estimate
        pass
    notes.append(f"working set = {working_factor:g} x the in-memory size (copies during joins and transforms)")
    return FrameEstimate(rows, cols, disk, mem, working, avail, fits, rec, savings, notes)


# ── deep-learning training ────────────────────────────────────────────────────
@dataclass
class TrainingEstimate:
    parameters: int
    static_bytes: int               # weights + gradients + optimiser state
    activation_bytes_per_sample: int
    peak_bytes: int                 # at the spec's batch size
    device: str
    device_free_bytes: int | None
    oom_risk: str                   # low | medium | high
    max_batch_size: int | None      # the largest batch that fits, measured activations
    seconds_per_epoch: float
    seconds_range: tuple            # (with early stopping as soon as patience allows, all epochs)
    cost_range_usd: tuple
    data_wait_share: float | None   # of a training step spent preparing / moving the batch
    assumptions: list = field(default_factory=list)

    def summary(self) -> str:
        gb = 1024 ** 3
        lo, hi = self.seconds_range
        return (f"{self.parameters:,} parameters on {self.device}: ~{self.seconds_per_epoch:.1f}s per epoch, {lo / 60:.1f}-{hi / 60:.1f} min in all, "
                f"peak memory ~{self.peak_bytes / gb:.2f} GB ({self.oom_risk} OOM risk"
                + (f"; the largest batch that fits is ~{self.max_batch_size}" if self.max_batch_size else "") + "), "
                f"cost ${self.cost_range_usd[0]:.2f}-${self.cost_range_usd[1]:.2f}")


def estimate_training(data, spec=None, *, target: str | None = None, device: str | None = None, steps: int = 4,
                      hourly_price: float | None = None, **overrides) -> TrainingEstimate:
    """Measure a few real training steps of ``spec`` on ``device`` and extrapolate to the full run."""
    import torch
    from torch import nn

    from ..dl import TrainSpec
    from ..dl.architectures import DEFAULT_FOR, build
    from ..dl.data import prepare
    from ..dl.devices import select_device
    spec = TrainSpec.build(spec, target=target, **overrides)
    dev = device or select_device(spec.resources.device, min_free_gb=spec.resources.min_free_gb)
    prep = prepare(data, spec.target, task=spec.task, val_fraction=spec.config.val_fraction, seed=spec.config.seed)
    arch = spec.architecture if spec.architecture != "auto" else DEFAULT_FOR[prep.encoder.kind]
    net = build(arch, prep.input_shape, prep.n_outputs, **spec.params).to(dev)
    n_params = sum(p.numel() for p in net.parameters())
    opt_states = 2 if spec.config.optimizer in ("adam", "adamw") else 1
    static = n_params * 4 * (2 + opt_states)
    opt = torch.optim.AdamW(net.parameters(), lr=spec.config.lr)
    loss_fn = nn.CrossEntropyLoss() if prep.encoder.task == "classification" else nn.MSELoss()
    bs = min(spec.config.batch_size, len(prep.x_train))
    probe = max(2, min(bs, 64))
    x = torch.from_numpy(prep.x_train[:probe]).to(dev)
    y = torch.from_numpy(prep.y_train[:probe]).to(dev)

    def step():
        opt.zero_grad(set_to_none=True)
        out = net(x)
        loss = loss_fn(out, y) if prep.encoder.task == "classification" else loss_fn(out.reshape(-1), y)
        loss.backward()
        opt.step()
    notes = []
    step()                                                     # warm-up (allocations, kernels)
    if dev.startswith("cuda"):
        torch.cuda.synchronize(dev)
        torch.cuda.reset_peak_memory_stats(dev)
        base = torch.cuda.memory_allocated(dev)
    t0 = time.perf_counter()
    for _ in range(steps):
        step()
    if dev.startswith("cuda"):
        torch.cuda.synchronize(dev)
    per_step = (time.perf_counter() - t0) / steps
    if dev.startswith("cuda"):
        act = max(0, torch.cuda.max_memory_allocated(dev) - base) / probe
        free: int | None = int(torch.cuda.mem_get_info(dev)[0])
        notes.append("activation memory measured on the GPU")
    else:
        # one forward pass with every activation kept, measured by the bytes of tensors it saves for backward
        saved: list[int] = []

        def pack(t):
            saved.append(t.numel() * t.element_size())
            return t
        with torch.autograd.graph.saved_tensors_hooks(pack, lambda t: t):
            out = net(x)
            (out.float().sum()).backward()
        act = sum(saved) / probe
        free = int(_machine().get("available_ram") or 0) or None
        notes.append("activation memory = the tensors kept for backward in one measured pass")
    # time to prepare and move a batch, as a share of a step
    tl = time.perf_counter()
    for _ in range(steps):
        torch.from_numpy(prep.x_train[:probe].copy()).to(dev)
    wait = (time.perf_counter() - tl) / steps
    per_sample = per_step / probe
    n_train = len(prep.x_train)
    epoch_s = per_sample * n_train * (1 + 0.1)                 # + ~10% for validation
    patience = spec.config.patience or spec.config.epochs
    lo_epochs = min(spec.config.epochs, patience + 2)
    peak = int(static + act * bs)
    risk = "low"
    max_bs = None
    if free:
        usable = free * 0.9
        risk = "high" if peak > usable else "medium" if peak > 0.7 * usable else "low"
        max_bs = int(max(1, (usable - static) // max(1, act))) if act > 0 else None
    price = hourly_price if hourly_price is not None else price_per_hour(cpus=_machine().get("cpus", 1) if dev == "cpu" else 4,
                                                                         ram_gb=16, gpus=1 if dev.startswith("cuda") else 0)
    secs = (epoch_s * lo_epochs, epoch_s * spec.config.epochs)
    notes += [f"time per sample measured over {steps} steps of {probe} rows on {dev}",
              f"early stopping can end training after ~{lo_epochs} epochs (patience {spec.config.patience}); the upper bound runs all {spec.config.epochs}",
              f"price ${price:.3f}/hour" + ("" if hourly_price is not None else " (list-price estimate; pass hourly_price= for yours)")]
    return TrainingEstimate(n_params, int(static), int(act), peak, dev, free, risk, max_bs, round(epoch_s, 3),
                            (round(secs[0], 1), round(secs[1], 1)), (round(secs[0] / 3600 * price, 4), round(secs[1] / 3600 * price, 4)),
                            round(min(1.0, wait / (per_step + wait)), 3), notes)


# ── model quality ─────────────────────────────────────────────────────────────
@dataclass
class LearningCurve:
    metric: str
    higher_is_better: bool
    points: list                    # [{"rows", "metric", "seconds"}]
    params: dict                    # fitted m(n) = a - b * n^-c (or a + b*n^-c for lower-is-better)
    time_exponent: float            # seconds ~ k * n^p

    def predict(self, rows: int) -> float:
        a, b, c = self.params["a"], self.params["b"], self.params["c"]
        v = a - b * rows ** (-c) if self.higher_is_better else a + b * rows ** (-c)
        lo_obs = min(p["metric"] for p in self.points)
        hi_obs = max(p["metric"] for p in self.points)
        return float(max(v, hi_obs) if self.higher_is_better else min(v, lo_obs))     # never predict worse than the best pilot

    def interval(self, rows: int) -> tuple:
        """A range for the prediction: the fitted curve vs the trend of the last two pilots."""
        p = self.predict(rows)
        if len(self.points) >= 2:
            (n1, m1), (n2, m2) = [(q["rows"], q["metric"]) for q in self.points[-2:]]
            slope = (m2 - m1) / max(1e-9, math.log(n2) - math.log(n1))
            alt = m2 + slope * (math.log(rows) - math.log(n2))
            lo, hi = sorted((p, alt))
            if self.higher_is_better:
                hi = min(hi, 1.0) if self.metric in ("auc", "roc_auc", "accuracy", "f1", "r2") else hi
            return round(lo, 4), round(hi, 4)
        return round(p, 4), round(p, 4)

    def seconds(self, rows: int) -> float:
        n0, t0 = self.points[-1]["rows"], self.points[-1]["seconds"]
        return float(t0 * (rows / n0) ** self.time_exponent)

    def rows_for(self, threshold: float) -> int | None:
        """Rows needed to reach ``threshold`` on the fitted curve (None if it plateaus below it)."""
        a, b, c = self.params["a"], self.params["b"], self.params["c"]
        if (self.higher_is_better and threshold >= a) or (not self.higher_is_better and threshold <= a):
            return None
        gap = (a - threshold) if self.higher_is_better else (threshold - a)
        return int(math.ceil((b / gap) ** (1 / c))) if b > 0 and gap > 0 else self.points[0]["rows"]

    def to_dict(self) -> dict:
        return {"metric": self.metric, "higher_is_better": self.higher_is_better, "points": self.points, "params": self.params,
                "time_exponent": self.time_exponent}


def fit_curve(points: list, higher_is_better: bool = True) -> tuple[dict, float]:
    """Fit m(n) = a -/+ b * n^-c through (rows, metric) points, and seconds ~ n^p."""
    ns = np.array([p["rows"] for p in points], dtype=float)
    ms = np.array([p["metric"] for p in points], dtype=float)
    ts = np.array([max(p["seconds"], 1e-3) for p in points], dtype=float)
    best = None
    sign = -1.0 if higher_is_better else 1.0
    for c in np.linspace(0.05, 1.5, 59):
        X = np.column_stack([np.ones_like(ns), sign * ns ** (-c)])
        coef, *_ = np.linalg.lstsq(X, ms, rcond=None)
        a, b = float(coef[0]), float(coef[1])
        if b < 0:
            continue
        err = float(np.sum((X @ coef - ms) ** 2))
        if best is None or err < best[0]:
            best = (err, a, b, float(c))
    if best is None:                                  # no improvement with more data: flat at the best pilot
        a = float(ms.max() if higher_is_better else ms.min())
        params = {"a": a, "b": 0.0, "c": 1.0}
    else:
        params = {"a": best[1], "b": best[2], "c": best[3]}
    p = float(np.polyfit(np.log(ns), np.log(ts), 1)[0]) if len(ns) >= 2 else 1.0
    return params, float(min(max(p, 0.3), 2.0))


def learning_curve(fit_and_score, data, target: str, *, sizes=(0.1, 0.2, 0.4), holdout: float = 0.2, max_rows: int | None = None,
                   metric: str = "auc", higher_is_better: bool = True, seed: int = 0) -> LearningCurve:
    """Pilot fits on growing samples. ``fit_and_score(train_df, holdout_df) -> metric value``."""
    import polars as pl
    df = data if isinstance(data, pl.DataFrame) else pl.from_pandas(data)
    df = df.filter(pl.col(target).is_not_null()).sample(fraction=1.0, shuffle=True, seed=seed)
    n_hold = max(50, int(df.height * holdout))
    hold, pool = df[:n_hold], df[n_hold:]
    if max_rows:
        pool = pool.head(max_rows)
    pts = []
    for f in sizes:
        n = max(50, int(pool.height * f))
        t0 = time.perf_counter()
        m = float(fit_and_score(pool[:n], hold))
        pts.append({"rows": n, "metric": round(m, 5), "seconds": round(time.perf_counter() - t0, 3)})
    params, p = fit_curve(pts, higher_is_better)
    return LearningCurve(metric, higher_is_better, pts, params, p)
