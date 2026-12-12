"""Intelligent execution planner: candidate plans for a workload under a memory, disk and accelerator budget,
each with predicted peak RAM, temporary SSD, runtime, quality and cost, and a recommendation.

Before choosing, the planner answers the eight questions explicitly (:attr:`PlanSet.answers`):

1. How large is the dataset?               (footers: bytes on disk, rows, bytes in memory)
2. How much RAM is available?              (measured, and the budget's working set)
3. How many CPU cores are available?
4. How much SSD space is available?        (free space and measured write / read speed)
5. Which algorithms can run incrementally? (the catalogue's families)
6. Which operations require disk spilling? (per plan: SQL / dedupe / external-memory pages)
7. Can we avoid processing unnecessary columns or rows? (pruning, pushdown, sampling, duplicates)
8. What is the lowest-cost execution strategy that meets the goal?

Quality comes from pilots (each candidate trained on the same block sample at two sizes, extrapolated with a
learning curve); runtime from measured read, featurize and training throughput; memory from each algorithm's
memory model plus the measured bytes per row. Every number says what it is based on.
"""

from __future__ import annotations

import dataclasses
import math
import time
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl

from ..bigdata.memory import format_size
from ..mci.estimate import fit_curve, price_per_hour
from .algorithms import (
    ALGORITHMS,
    WORKER_RUNTIME,
    WORKLOAD_GPU_GUIDANCE,
    algorithms_for,
    get_algorithm,
    library_overhead,
    library_overhead_fresh,
)
from .evaluate import class_weights, holdout_mask, pilot, primary_metric
from .featurize import StreamingFeaturizer
from .reduction import column_pruning, predicate_pushdown
from .sketches import hash_rows

__all__ = ["FAMILIES", "MODES", "ExecutionPlan", "PlanSet", "build_plans"]

MODES = ("in_memory", "streaming", "out_of_core", "distributed")
FAMILIES = ("ZeroGPU", "Hybrid", "Distributed")


def _fmt_secs(s: float | None) -> str:
    if s is None or not math.isfinite(s):
        return "not measured"
    if s < 90:
        return f"{s:.0f} s"
    if s < 5400:
        return f"{s / 60:.0f} min"
    return f"{s / 3600:.1f} h"


@dataclasses.dataclass
class ExecutionPlan:
    name: str
    family: str
    mode: str
    algorithm: str
    label: str
    accelerator: str
    workers: int
    batch_rows: int
    partition_bytes: int
    memory_limit: int
    est_peak_memory: int
    est_temp_disk: int
    est_runtime_s: float | None
    runtime_range: tuple
    metric: str
    est_quality: float | None
    pilot_quality: float | None
    quality_basis: str
    est_cost: float | None
    gpu: str
    passes: int
    train_rows: int | None                # None: every row; else a sample of this many rows
    holdout_rows: int
    fits: bool
    reasons: list
    spills: list
    stages: list
    notes: list = dataclasses.field(default_factory=list)

    @property
    def execution(self) -> str:
        bits = {"in_memory": "in memory", "streaming": "streaming + incremental", "out_of_core": "streaming + external memory (SSD)",
                "distributed": "distributed + incremental"}[self.mode]
        return bits + (f" on a {self.train_rows:,}-row sample" if self.train_rows else "")

    def table(self, profile=None) -> list:
        """The execution estimate, resource by resource."""
        rows = []
        if profile is not None:
            rows.append(("Input data", f"{format_size(profile.disk_bytes)} on disk, {profile.rows or 0:,} rows"))
        rows += [("RAM limit", format_size(self.memory_limit)), ("Peak RAM (estimated)", format_size(self.est_peak_memory)),
                 ("CPU workers", str(self.workers)),
                 ("GPU", "used" if self.accelerator == "gpu" else ("not required" if self.gpu == "none" else
                                                                  f"not required ({'optional' if self.gpu == 'optional' else 'would help'})")),
                 ("Temporary SSD", format_size(self.est_temp_disk) if self.est_temp_disk else "none"),
                 ("Execution", self.execution), ("Algorithm", self.label),
                 ("Estimated runtime", f"{_fmt_secs(self.est_runtime_s)} (range {_fmt_secs(self.runtime_range[0])} - "
                                       f"{_fmt_secs(self.runtime_range[1])})" if self.est_runtime_s else "not measured"),
                 ("Expected quality", f"{self.metric} {self.est_quality:.4f} ({self.quality_basis})" if self.est_quality is not None
                  else "not measured"),
                 ("Estimated cost", f"${self.est_cost:.4f}" if self.est_cost is not None else "not measured")]
        return rows

    def to_dict(self) -> dict:
        d = dataclasses.asdict(self)
        d["execution"] = self.execution
        return d


@dataclasses.dataclass
class PlanSet:
    profile: Any
    resources: Any
    budget: Any
    plans: list
    recommended: str | None
    why: str
    answers: list
    reduction: dict
    metric: str
    higher_is_better: bool
    objective: str
    featurizer: Any
    pilots: dict
    warnings: list
    substitution: Any = None
    seconds: float = 0.0
    measured: dict = dataclasses.field(default_factory=dict)

    def get(self, name: str | None = None) -> ExecutionPlan:
        name = name or self.recommended
        for p in self.plans:
            if p.name == name:
                return p
        raise KeyError(f"no plan named {name!r}; plans: {[p.name for p in self.plans]}")

    @property
    def best(self) -> ExecutionPlan | None:
        return self.get() if self.recommended else None

    def compare(self) -> pl.DataFrame:
        return pl.DataFrame([{
            "plan": p.name, "family": p.family, "execution": p.execution, "algorithm": p.algorithm, "fits": p.fits,
            "peak_ram": format_size(p.est_peak_memory), "temp_ssd": format_size(p.est_temp_disk), "workers": p.workers,
            "gpu": p.accelerator == "gpu", "runtime": _fmt_secs(p.est_runtime_s), "runtime_s": p.est_runtime_s,
            f"pilot_{p.metric}": None if p.pilot_quality is None else round(p.pilot_quality, 4),
            p.metric: None if p.est_quality is None else round(p.est_quality, 4),
            "cost_usd": None if p.est_cost is None else round(p.est_cost, 4),
            "why_not": "; ".join(p.reasons) if not p.fits else ""} for p in self.plans])

    def summary(self) -> str:
        lines = ["Adaptive Compute Engine - execution plan", ""]
        lines += [f"{i}. {q}\n   {a}" for i, (q, a) in enumerate(self.answers, 1)]
        lines.append("")
        with pl.Config(tbl_rows=50, tbl_cols=20, tbl_width_chars=220, fmt_str_lengths=60):
            lines.append(str(self.compare().drop("runtime_s")))
        if self.recommended:
            lines += ["", f"Recommended: {self.recommended} - {self.why}", ""]
            lines += [f"  {k:<22} {v}" for k, v in self.get().table(self.profile)]
        if self.substitution is not None:
            lines += ["", self.substitution.summary()]
        lines += [f"warning: {w}" for w in self.warnings]
        return "\n".join(lines)

    def to_dict(self) -> dict:
        return {"plans": [p.to_dict() for p in self.plans], "recommended": self.recommended, "why": self.why,
                "answers": [{"question": q, "answer": a} for q, a in self.answers], "reduction": self.reduction,
                "metric": self.metric, "higher_is_better": self.higher_is_better, "objective": self.objective,
                "profile": self.profile.to_dict(), "resources": self.resources.to_dict(), "budget": self.budget.to_dict(),
                "warnings": self.warnings, "measured": self.measured, "seconds": round(self.seconds, 2),
                "substitution": None if self.substitution is None else self.substitution.to_dict(),
                "pilots": {k: {kk: vv for kk, vv in v.items() if kk != "learner"} for k, v in self.pilots.items()},
                "gpu_guidance": [{"workload": w, "gpu": g} for w, g in WORKLOAD_GPU_GUIDANCE]}


# ------------------------------------------------------------------------------------------- measurement
def _measure_read(src, columns, batch_rows: int, max_rows: int = 300_000) -> tuple:
    """Sequential read throughput (rows/s, bytes/s) of the projected columns."""
    t = time.perf_counter()
    rows = nbytes = 0
    for b in src.batches(columns=columns, batch_rows=batch_rows):
        rows += b.height
        nbytes += b.estimated_size()
        if rows >= max_rows:
            break
    secs = max(1e-6, time.perf_counter() - t)
    _release_arrow_memory()
    return rows / secs, nbytes / secs, (nbytes / rows if rows else 0.0)


def _release_arrow_memory():
    """Hand freed Arrow buffers back to the OS (mimalloc / jemalloc keep them otherwise)."""
    try:
        import pyarrow as pa
        pa.default_memory_pool().release_unused()
    except Exception:  # noqa: BLE001
        pass


def _pilot_data(src, profile, feat: StreamingFeaturizer, *, rows: int, holdout: float, filter, seed: int):
    cols = feat.input_columns + ([profile.target] if profile.target else [])
    df = src.block_sample(rows, seed=seed, columns=cols, filter=filter)
    if profile.target:
        df = df.filter(pl.col(profile.target).is_not_null())
    t = time.perf_counter()
    X = feat.transform(df)
    feat_rps = len(df) / max(1e-6, time.perf_counter() - t)
    y = feat.target_array(df) if profile.target else None
    hold = holdout_mask(hash_rows(df), max(holdout, 0.2))
    if profile.task == "classification" and y is not None:
        ok = y >= 0
        X, y, hold = X[ok], y[ok], hold[ok]
    return X[~hold], (None if y is None else y[~hold]), X[hold], (None if y is None else y[hold]), feat_rps, df


def _run_pilots(a: dict) -> dict:
    """Train every candidate on the same block sample at three sizes (runs in its own process by default)."""
    from .resources import tree_rss
    Xtr, ytr, Xte, yte, feat_rps, _ = _pilot_data(a["src"], a["profile"], a["feat"], rows=a["pilot_rows"], holdout=a["holdout"],
                                                  filter=a["filter"], seed=a["seed"])
    pilots: dict = {}
    peak = tree_rss()
    for name in a["candidates"]:
        spec = get_algorithm(name)
        pts: list = []
        for frac in (0.25, 0.5, 1.0):
            n = max(200, int(len(Xtr) * frac))
            try:
                r = pilot(name, a["profile"].task, a["profile"].classes, Xtr[:n], ytr[:n], Xte, yte, passes=min(spec.passes, 2),
                          seed=a["seed"], workers=a["workers"], use_gpu=False, y_mean=a["y_mean"], y_std=a["y_std"],
                          weights=a["weights"])
            except Exception as exc:  # noqa: BLE001 - a candidate that fails its pilot is reported, not fatal
                pts = []
                pilots[name] = {"error": f"{type(exc).__name__}: {exc}"}
                break
            pts.append({"rows": n, "metric": r["metrics"].get(a["metric"], float("nan")), "seconds": r["seconds"],
                        "rows_per_s": r["rows_per_s"], "metrics": r["metrics"]})
            peak = max(peak, tree_rss())
        if pts:
            pilots[name] = {"points": pts, "metrics": pts[-1]["metrics"], "rows_per_s": pts[-1]["rows_per_s"]}
    return {"pilots": pilots, "featurize_rows_per_s": feat_rps, "pilot_rows": len(Xtr), "peak_rss": peak}


def _pilots_in_subprocess(args: dict, spill: Path) -> dict:
    """Run :func:`_run_pilots` with ``python -m mlpilot.zerogpu.planner`` (no multiprocessing pool, so scripts and
    notebooks without a ``__main__`` guard work), passing inputs and results as pickles in the spill directory."""
    import os
    import pickle
    import subprocess
    import sys
    import uuid
    spill.mkdir(parents=True, exist_ok=True)
    tag = uuid.uuid4().hex[:10]
    inp, outp = spill / f"pilot-{tag}.in", spill / f"pilot-{tag}.out"
    inp.write_bytes(pickle.dumps(args))
    root = str(Path(__file__).resolve().parents[2])
    env = dict(os.environ, PYTHONPATH=os.pathsep.join([root, os.environ.get("PYTHONPATH", "")]).rstrip(os.pathsep),
               PYTHONIOENCODING="utf-8")
    try:
        proc = subprocess.run([sys.executable, "-m", "mlpilot.zerogpu.planner", "_pilot", str(inp), str(outp)], env=env,
                              capture_output=True, text=True, encoding="utf-8", errors="replace")
        if proc.returncode != 0 or not outp.exists():
            tail = "\n".join((proc.stderr or proc.stdout or "").strip().splitlines()[-5:])
            raise RuntimeError(f"pilot process failed (exit {proc.returncode}):\n{tail}")
        return pickle.loads(outp.read_bytes())
    finally:
        for f in (inp, outp):
            try:
                f.unlink()
            except OSError:
                pass


# ------------------------------------------------------------------------------------------- planning
def build_plans(engine, src, profile, *, algorithm: str = "auto", objective: str = "balanced", filter=None,
                epochs: int | None = None, pilot_enabled: bool = True, pilot_rows: int = 40_000, holdout: float = 0.1,
                hash_dims: int = 32, onehot_max: int = 32, candidates=None, dedupe: bool = False, task: str | None = None,
                class_weight: str | None = None, isolate_pilots: bool = True) -> PlanSet:
    t0 = time.perf_counter()
    res, budget = engine.resources(), engine.budget()
    task = profile.task or task or "anomaly"
    feat = StreamingFeaturizer(onehot_max=onehot_max, hash_dims=hash_dims).fit(profile)
    F = max(1, feat.n_features)
    C = len(profile.classes) if profile.classes else 1
    R = int(profile.rows or 0)
    metric, hib = primary_metric(task, C)
    warnings = budget.warnings(res)
    if not src.in_memory:
        from .reduction import small_files
        sf = small_files(src)
        if sf is not None:
            warnings.append(sf["advice"])
    working = budget.working_bytes
    allowed = engine.allowed_modes()

    # ---- measurements
    read_cols = feat.input_columns + ([profile.target] if profile.target else [])
    read_rps, read_bps, raw_bpr = _measure_read(src, read_cols, 65_536)
    raw_bpr = raw_bpr or profile.bytes_per_row or 64.0
    per_row = raw_bpr * 4 + F * 4 * 8             # see algorithms._batch: measured, allocator slack included
    batch_rows = int(min(262_144, max(2_048, working * 0.3 / per_row)))
    batch_rows = 1 << int(math.log2(batch_rows))
    holdout_rows = int(min(200_000, max(1_000, working * 0.05 / (F * 4 + 16)), max(1_000, R * holdout)))
    measured = {"read_rows_per_s": round(read_rps), "read_mb_per_s": round(read_bps / 1e6, 1), "raw_bytes_per_row": round(raw_bpr, 1),
                "features": F, "batch_rows": batch_rows, "holdout_rows": holdout_rows}

    # ---- candidates
    if candidates is None:
        if algorithm != "auto":
            candidates = [algorithm]
        else:
            candidates = [a.name for a in algorithms_for(task) if a.name != "random_forest" or R <= 2_000_000]
    for a in candidates:
        spec = get_algorithm(a)
        if task not in spec.tasks:
            raise ValueError(f"{a} does not support task {task!r} (it supports {spec.tasks})")

    # ---- pilots (same sample for every candidate)
    pilots: dict = {}
    feat_rps = None
    weights = class_weights(profile.class_counts, profile.classes, class_weight)
    tc = profile.columns.get(profile.target) if profile.target else None
    y_mean = float(tc.mean) if tc is not None and tc.mean is not None and task == "regression" else 0.0
    y_std = float(tc.std) if tc is not None and tc.std and task == "regression" else 1.0
    if pilot_enabled and task in ("classification", "regression") and R:
        args = dict(src=src, profile=profile, feat=feat, candidates=candidates, pilot_rows=pilot_rows, holdout=holdout,
                    filter=filter, seed=engine.seed, metric=metric, workers=budget.worker_count, y_mean=y_mean, y_std=y_std,
                    weights=weights)
        if isolate_pilots:
            # a separate short-lived process: its libraries and arrays never inflate the process that will train
            out = _pilots_in_subprocess(args, budget.spill_path)
        else:
            out = _run_pilots(args)
        pilots, feat_rps = out["pilots"], out["featurize_rows_per_s"]
        measured.update(pilot_rows=out["pilot_rows"], featurize_rows_per_s=round(feat_rps), pilot_peak_rss=out["peak_rss"],
                        pilot_process="separate" if isolate_pilots else "inline")

    # ---- the runtime the fit will start from: this process after the pilots (libraries loaded), measured
    import gc

    from .resources import tree_rss
    gc.collect()
    runtime_rss = tree_rss()
    measured["process_rss_after_pilots"] = runtime_rss

    # ---- the plans
    def runtime(a, rows, passes, workers, train_rps):
        if not R:
            return None
        rr = read_rps or 1e5
        fr = feat_rps or 2e5
        tr = train_rps or {"incremental": 2e5, "external_memory": 5e4, "in_memory": 3e4}[get_algorithm(a).family]
        spec = get_algorithm(a)
        if spec.family == "in_memory":
            p = 1.0
            if a in pilots and len(pilots[a].get("points", [])) == 2:
                p = fit_curve(pilots[a]["points"], hib)[1]
            n0 = pilots[a]["points"][-1]["rows"] if a in pilots and pilots[a].get("points") else 10_000
            t0_ = n0 / tr
            train_t = t0_ * (rows / max(1, n0)) ** p
            read_t = (R if rows >= R * 0.9 else rows * 2) / rr
            return read_t + rows / fr + train_t
        if spec.family == "external_memory":
            per_pass = R / rr + R / fr
            n0 = pilots[a]["points"][-1]["rows"] if a in pilots and pilots[a].get("points") else 10_000
            return 2 * per_pass + (n0 / tr) * (R / n0) * 1.3          # two reads to build pages, then boosting from SSD
        eff = 1.0 if workers == 1 else 0.75
        return passes * (R / rr + R / fr + R / tr) / (workers * eff)

    def quality(a, rows):
        if a not in pilots or not pilots[a].get("points"):
            return None, None, "no pilot" if not pilot_enabled else (pilots.get(a, {}).get("error") or "no pilot")
        pts = pilots[a]["points"]
        last = pts[-1]["metric"]
        if not np.isfinite(last):
            return None, None, "metric undefined on the pilot"
        params, _ = fit_curve(pts, hib)
        sign = -1.0 if hib else 1.0
        proj = params["a"] + sign * params["b"] * max(rows, 1) ** (-params["c"])
        # a curve through three small pilots can promise too much: never project more than the gain
        # observed when the pilot doubled (its last two sizes)
        prev = pts[-2]["metric"] if len(pts) > 1 else last
        gain = abs(last - prev) if np.isfinite(prev) else 0.0
        if hib:
            proj = min(max(proj, last), last + gain)
            if metric in ("auc", "accuracy", "f1", "explained_variance"):
                proj = min(proj, 1.0)
        else:
            proj = max(min(proj, last), last - gain)
        return float(proj), float(last), (f"measured {last:.4f} on a {pts[-1]['rows']:,}-row pilot, projected to {rows:,} rows "
                                          "with a learning curve (capped at the gain from the last doubling of the pilot)")

    plans: list = []
    spill_disk = budget.disk_bytes

    def need(a, mode, workers, rows_for_mem) -> tuple:
        """(working memory, runtime baseline) of a plan. The constants are measured, not guessed: see
        algorithms._batch; the holdout is held as float32 and copied to float64 when scored."""
        spec = get_algorithm(a)
        w_batch = min(batch_rows, max(1, rows_for_mem))
        hold = holdout_rows * (F * 12 + 32)
        bloom = 0
        if dedupe:
            from .sketches import BloomFilter
            bloom = BloomFilter.bytes_for(max(R, 1), 1e-4)
        if mode == "distributed":
            # every worker is a process of its own: its runtime, one batch and its Bloom filter; the holdout
            # comes back to this process
            per = WORKER_RUNTIME + library_overhead_fresh(a) + spec.memory_bytes(rows_for_mem, F, C, w_batch)                 + int(w_batch * raw_bpr * 4) + bloom
            mem = per * workers + hold + 32 * 1024 ** 2
        else:
            mem = spec.memory_bytes(rows_for_mem, F, C, w_batch) + int(w_batch * raw_bpr * 4) + hold + bloom + 32 * 1024 ** 2
            if spec.family == "in_memory":
                mem += int(rows_for_mem * raw_bpr * 2)     # the raw frame and its train / holdout split while featurising
        return int(mem), runtime_rss + library_overhead(a)

    def rows_fitting(a) -> int:
        """Largest training sample (rows) whose plan fits the budget, by bisection on the same model."""
        lo, hi = 0, R
        while hi - lo > max(1_000, R // 200):
            mid = (lo + hi) // 2
            mem, base = need(a, "in_memory", 1, mid)
            lo, hi = (mid, hi) if base + mem <= budget.memory_bytes * 0.95 else (lo, mid)
        return lo

    def add(a, family, mode, accel, workers, train_rows, notes=()):
        spec = get_algorithm(a)
        rows_for_mem = train_rows or R
        w_batch = min(batch_rows, max(1, rows_for_mem))
        mem, base = need(a, mode, workers, rows_for_mem)
        disk = spec.disk_bytes(rows_for_mem, F) if mode == "out_of_core" else 0
        peak = base + mem
        room = budget.memory_bytes - base
        reasons = []
        if mem > room:
            reasons.append(f"needs ~{format_size(mem)} working memory, the budget leaves {format_size(max(0, room))} "
                           f"after the {format_size(base)} runtime")
        if disk > spill_disk:
            reasons.append(f"needs ~{format_size(disk)} temporary SSD, max_disk is {format_size(spill_disk)}")
        if disk > res.disk_free:
            reasons.append(f"needs ~{format_size(disk)} SSD, {format_size(res.disk_free)} free")
        if accel == "gpu" and not res.has_gpu:
            reasons.append("no GPU on this machine")
        passes = epochs or spec.passes
        train_rps = pilots.get(a, {}).get("rows_per_s")
        rt = runtime(a, train_rows or R, passes if spec.family == "incremental" else 1, workers, train_rps)
        if rt is not None and accel == "gpu":
            notes = (*notes, "runtime is the CPU estimate: GPU speed is measured only on a machine with a GPU")
        q, pq_, basis = quality(a, int((train_rows or R) * (1 - holdout)))
        hours = (rt or 0) / 3600
        cost = None if rt is None else hours * (price_per_hour(cpus=workers if mode == "distributed" else budget.worker_count,
                                                                ram_gb=budget.memory_bytes / 1e9 * (workers if mode == "distributed" else 1))
                                                 + (price_per_hour(gpus=1) if accel == "gpu" else 0))
        spills = []
        if mode == "out_of_core":
            spills.append("XGBoost external-memory pages on SSD")
        if dedupe:
            spills.append("none for duplicates (Bloom filter in RAM)")
        stages = [{"stage": "read", "backend": "Arrow scanner (projection + predicate pushdown)", "mode": "streaming"},
                  {"stage": "featurize", "backend": "Polars expressions + Rust hashing", "mode": "per batch"},
                  {"stage": "train", "backend": spec.cpu_approach + (" on CUDA" if accel == "gpu" else ""), "mode": mode},
                  {"stage": "evaluate", "backend": f"{holdout_rows:,}-row hash holdout", "mode": "in memory"}]
        name = f"{family.lower()}-{mode.replace('_', '-')}-{a}" + ("-sample" if train_rows else "")
        plans.append(ExecutionPlan(
            name=name, family=family, mode=mode, algorithm=a, label=spec.label, accelerator=accel, workers=workers,
            batch_rows=w_batch, partition_bytes=int(max(16e6, working * 0.25 / max(1, workers))), memory_limit=budget.memory_bytes,
            est_peak_memory=int(peak), est_temp_disk=int(disk), est_runtime_s=rt, runtime_range=((rt or 0) * 0.7, (rt or 0) * 1.6),
            metric=metric, est_quality=q, pilot_quality=pq_, quality_basis=basis, est_cost=cost, gpu=spec.gpu, passes=passes,
            train_rows=train_rows, holdout_rows=holdout_rows, fits=not reasons, reasons=reasons, spills=spills, stages=stages,
            notes=list(notes)))

    for a in candidates:
        spec = get_algorithm(a)
        if spec.family == "in_memory":
            if "in_memory" in allowed:
                add(a, "ZeroGPU", "in_memory", "cpu", budget.worker_count, None)
                if not plans[-1].fits and R:
                    n_fit = rows_fitting(a)
                    if n_fit >= 1_000:
                        add(a, "ZeroGPU", "in_memory", "cpu", budget.worker_count, min(n_fit, R),
                            notes=[f"trained on a uniform sample of {min(n_fit, R):,} of {R:,} rows (what fits)"])
            if spec.gpu != "none" and "hybrid" in allowed:
                add(a, "Hybrid", "in_memory", "gpu", budget.worker_count, None)
        elif spec.family == "external_memory":
            if "out_of_core" in allowed:
                add(a, "ZeroGPU", "out_of_core", "cpu", budget.worker_count, None)
            if "hybrid" in allowed:
                add(a, "Hybrid", "out_of_core", "gpu", budget.worker_count, None)
        else:
            if "streaming" in allowed:
                add(a, "ZeroGPU", "streaming", "cpu", 1, None)
            if spec.mergeable and "distributed" in allowed and budget.worker_count > 1:
                # as many workers as the budget holds (each is a process with its own runtime)
                w = budget.worker_count
                while w > 2 and sum(need(a, "distributed", w, R)) > budget.memory_bytes:
                    w -= 1
                add(a, "Distributed", "distributed", "cpu", w, None,
                    notes=[f"{w} of {budget.worker_count} workers: that is what the memory budget holds"]
                    if w < budget.worker_count else ())
            if spec.gpu != "none" and "hybrid" in allowed:
                add(a, "Hybrid", "streaming", "gpu", 1, None)

    # ---- recommendation
    ok = [p for p in plans if p.fits]
    recommended, why = None, "no plan fits the budget: raise max_memory / max_disk, add workers or filter the data"
    if ok:
        scored = [p for p in ok if p.est_quality is not None]
        if objective == "speed" or not scored:
            pick = min(ok, key=lambda p: p.est_runtime_s or float("inf"))
            why = "fastest plan that fits" + ("" if scored else " (no pilot quality to compare)")
        else:
            best_q = max(p.est_quality for p in scored) if hib else min(p.est_quality for p in scored)
            tol = {"accuracy": 0.0, "balanced": 0.005, "cost": 0.02}.get(objective, 0.005)
            tol_abs = tol if metric in ("auc", "accuracy", "f1", "r2") else tol * abs(best_q)
            near = [p for p in scored if (p.est_quality >= best_q - tol_abs if hib else p.est_quality <= best_q + tol_abs)]
            pick = min(near, key=lambda p: (p.est_cost if p.est_cost is not None else float("inf"), p.est_runtime_s or 0))
            why = {"accuracy": "highest expected quality that fits",
                   "cost": f"cheapest plan within {tol} {metric} of the best",
                   }.get(objective, f"cheapest plan within {tol} {metric} of the best expected quality")
            why += f" ({metric} {pick.est_quality:.4f}, {_fmt_secs(pick.est_runtime_s)}, ~${pick.est_cost:.4f})"
        recommended = pick.name

    # ---- reduction and answers
    pruning = column_pruning(profile, src, feat.input_columns)
    pushdown = predicate_pushdown(src, filter)
    reduction = {"columns": pruning, "pushdown": pushdown, "sketch_memory": profile.sketch_memory_bytes,
                 "sampling": [p.notes[0] for p in plans if p.train_rows],
                 "duplicates": None if profile.duplicates is None else {"rows": profile.duplicates, "method": profile.duplicates_method}}
    incremental = [a.label for a in ALGORITHMS.values() if a.family == "incremental" and task in a.tasks]
    external = [a.label for a in ALGORITHMS.values() if a.family == "external_memory" and task in a.tasks]
    inmem = [a.label for a in ALGORITHMS.values() if a.family == "in_memory" and task in a.tasks]
    io = (f"; reads {format_size(pruning['bytes_read_per_pass'])} of {format_size(pruning['bytes_on_disk'])} per pass "
          f"({pruning['io_saved_pct']}% less)") if "bytes_on_disk" in pruning else ""
    pick_plan = next((p for p in plans if p.name == recommended), None)
    answers = [
        ("How large is the dataset?",
         f"{format_size(profile.disk_bytes)} on disk ({profile.format}), {R:,} rows{'' if profile.rows_exact else ' (estimated)'}, "
         f"~{format_size(profile.in_memory_bytes or 0)} in memory, {len(profile.columns)} columns -> {F} encoded features"),
        ("How much RAM is available?",
         f"{format_size(res.available_ram or 0)} available of {format_size(res.total_ram or 0)}; budget {format_size(budget.memory_bytes)} "
         f"for the whole process: {format_size(max(0, budget.memory_bytes - runtime_rss))} working set after the "
         f"{format_size(runtime_rss)} runtime (Python and libraries, measured)"),
        ("How many CPU cores are available?",
         f"{res.cpus} logical ({res.physical_cpus or '?'} physical); the budget uses {budget.worker_count}"),
        ("How much SSD space is available?",
         f"{format_size(res.disk_free)} free at {res.spill_dir}" + (f", writes {format_size(res.disk_write_bps)}/s" if res.disk_write_bps else "")
         + f"; spill budget {format_size(budget.disk_bytes)}"),
        ("Which algorithms can run incrementally?",
         f"incremental: {', '.join(incremental) or 'none'}; external memory: {', '.join(external) or 'none'}; "
         f"need RAM for their rows: {', '.join(inmem) or 'none'}"),
        ("Which operations require disk spilling?",
         ("; ".join(sorted({s for p in plans for s in p.spills})) or "none of the candidate plans spill")
         + "; exact dedupe, large joins and high-cardinality group-bys go through DuckDB, which spills to SSD"),
        ("Can we avoid processing unnecessary columns or rows?",
         f"{len(pruning['columns_dropped'])} of {pruning['columns_total']} columns pruned{io}; {pushdown['note']}"
         + (f"; {profile.duplicates:,} duplicate rows found" if profile.duplicates else "")),
        ("What is the lowest-cost execution strategy?",
         (f"{pick_plan.name}: {pick_plan.execution}, {pick_plan.label}, peak ~{format_size(pick_plan.est_peak_memory)}, "
          f"{_fmt_secs(pick_plan.est_runtime_s)}, ~${pick_plan.est_cost:.4f}" if pick_plan and pick_plan.est_cost is not None
          else (pick_plan.name if pick_plan else why))),
    ]
    ps = PlanSet(profile=profile, resources=res, budget=budget, plans=plans, recommended=recommended, why=why, answers=answers,
                 reduction=reduction, metric=metric, higher_is_better=hib, objective=objective, featurizer=feat, pilots=pilots,
                 warnings=warnings, measured=measured)
    ps.seconds = time.perf_counter() - t0
    return ps


if __name__ == "__main__":       # python -m mlpilot.zerogpu.planner _pilot <in.pkl> <out.pkl>
    import pickle
    import sys
    if len(sys.argv) == 4 and sys.argv[1] == "_pilot":
        _args = pickle.loads(Path(sys.argv[2]).read_bytes())
        Path(sys.argv[3]).write_bytes(pickle.dumps(_run_pilots(_args)))
