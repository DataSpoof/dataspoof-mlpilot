"""The Adaptive Compute Engine: profile -> plan -> execute -> measure, inside a memory, disk and accelerator budget.

    from mlpilot import MLPilot

    engine = MLPilot.Engine(execution="adaptive", max_memory="4GB", max_disk="100GB", accelerator="cpu", workers=4)
    plans = engine.plan("transactions/", target="is_fraud")      # the eight questions + candidate plans
    print(plans.summary())
    result = engine.fit(data="transactions/", target="is_fraud")  # runs the recommended plan
    print(result.summary())                                        # model, metrics, runtime, peak RAM, disk, cost
    engine.predict(result.model, "new_transactions/", output="scores.parquet")

Execution modes (``execution=``): ``adaptive`` (choose), ``zerogpu`` (CPU only: in memory, streaming or
out-of-core), ``hybrid`` (CPU for data work, GPU for training stages that benefit), ``distributed`` (CPU worker
processes, or a Dask cluster via ``cluster=``), or force ``in_memory`` / ``streaming`` / ``out_of_core``.

What is enforced while it runs: a governor samples the process tree's RSS; at 85 % of ``max_memory`` the batch
size halves, above it the run checkpoints and stops with ``MemoryBudgetExceeded`` (resume with ``resume=True``);
spill files are capped by ``max_disk``; DuckDB gets ``memory_limit``, ``temp_directory`` and
``max_temp_directory_size``.
"""

from __future__ import annotations

import dataclasses
import gc
import hashlib
import json
import pickle
import tempfile
import time
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl

from ..bigdata.memory import MemoryBudgetExceeded, format_size
from ..mci.estimate import price_per_hour
from .algorithms import get_algorithm, make_learner, merge_learners
from .evaluate import class_weights, holdout_mask, primary_metric, score
from .featurize import StreamingFeaturizer
from .planner import (
    ExecutionPlan,
    PlanSet,
    _fmt_secs,
    _release_arrow_memory,
    build_plans,
)
from .profile import DataProfile, profile_data
from .resources import (
    Budget,
    IOMeter,
    MemoryGovernor,
    ResourceProfile,
    resource_profile,
)
from .sketches import BloomFilter, hash_rows
from .source import as_source
from .substitution import (
    DEFAULT_ALTERNATIVES,
    Substitution,
    SubstitutionRequired,
    propose_substitution,
)

__all__ = ["EXECUTIONS", "Engine", "EngineResult", "ZeroGPUModel"]

EXECUTIONS = ("adaptive", "zerogpu", "hybrid", "distributed", "in_memory", "streaming", "out_of_core")


class _InjectedFailure(RuntimeError):
    """Raised by ``_fail_after_batches`` (fault-injection tests and the benchmark's recovery run)."""


# ----------------------------------------------------------------------------------------------- the model
class ZeroGPUModel:
    """A featurizer and a trained learner: scores Polars / pandas frames batch by batch."""

    def __init__(self, featurizer: StreamingFeaturizer, learner, *, algorithm: str, task: str, target: str | None,
                 metrics: dict | None = None, plan: str | None = None):
        self.featurizer, self.learner, self.algorithm, self.task, self.target = featurizer, learner, algorithm, task, target
        self.metrics, self.plan = metrics or {}, plan
        self.created = time.strftime("%Y-%m-%dT%H:%M:%S")

    @property
    def classes(self):
        return self.featurizer.classes_

    def _X(self, df) -> np.ndarray:
        if not isinstance(df, pl.DataFrame):
            df = pl.from_pandas(df)
        return self.featurizer.transform(df)

    def predict(self, df) -> np.ndarray:
        X = self._X(df)
        if self.task == "classification":
            idx = self.learner.predict_proba(X).argmax(1)
            return np.asarray(self.featurizer.decode(idx), dtype=object)
        return self.learner.predict(X)

    def predict_proba(self, df) -> np.ndarray:
        return self.learner.predict_proba(self._X(df))

    def score_samples(self, df) -> np.ndarray:
        return self.learner.score_samples(self._X(df))

    def save(self, path) -> Path:
        p = Path(path)
        p.mkdir(parents=True, exist_ok=True)
        (p / "model.pkl").write_bytes(pickle.dumps(self))
        (p / "model.json").write_text(json.dumps({"format": "mlpilot.zerogpu/1", "algorithm": self.algorithm, "task": self.task,
                                                  "target": self.target, "features": self.featurizer.feature_names_,
                                                  "inputs": self.featurizer.input_columns, "classes": None if self.classes is None
                                                  else [str(c) for c in self.classes], "metrics": self.metrics, "plan": self.plan,
                                                  "created": self.created}, indent=2, default=str), encoding="utf-8")
        return p

    @staticmethod
    def load(path) -> ZeroGPUModel:
        """Load a saved model. Only load files you trust: this unpickles."""
        return pickle.loads((Path(path) / "model.pkl").read_bytes())


# ----------------------------------------------------------------------------------------------- the result
@dataclasses.dataclass
class EngineResult:
    model: ZeroGPUModel
    plan: ExecutionPlan
    metrics: dict
    history: list
    runtime_s: float
    cpu_seconds: float
    peak_rss: int
    working_peak: int
    memory_limit: int
    pressure_events: int
    batch_shrinks: int
    disk_read_bytes: int
    disk_write_bytes: int
    spill_peak_bytes: int
    rows_read: int
    rows_trained: int
    holdout_rows: int
    duplicates_skipped: int
    passes: int
    throughput_rows_s: float
    cost_usd: float
    gpu_used: bool
    resumed: bool
    checkpoint: str | None
    timeline: list
    planset: PlanSet | None = None
    substitution: Substitution | None = None
    notes: list = dataclasses.field(default_factory=list)

    @property
    def within_budget(self) -> bool:
        return self.peak_rss <= self.memory_limit

    def predicted_vs_actual(self) -> dict:
        p = self.plan
        m = self.metrics.get(p.metric)
        return {"runtime_s": {"predicted": p.est_runtime_s, "actual": self.runtime_s},
                "peak_ram": {"predicted": p.est_peak_memory, "actual": self.peak_rss},
                "temp_disk": {"predicted": p.est_temp_disk, "actual": self.spill_peak_bytes},
                p.metric: {"predicted": p.est_quality, "actual": m},
                "cost_usd": {"predicted": p.est_cost, "actual": self.cost_usd}}

    def summary(self) -> str:
        pva = self.predicted_vs_actual()
        mt = ", ".join(f"{k} {v:.4f}" for k, v in self.metrics.items() if isinstance(v, float))
        lines = [f"MLPilot engine: {self.plan.name} ({self.plan.execution}, {self.plan.label})",
                 f"  metrics (holdout, {self.holdout_rows:,} rows): {mt}",
                 f"  runtime {_fmt_secs(self.runtime_s)} (predicted {_fmt_secs(self.plan.est_runtime_s)}), CPU {self.cpu_seconds:.0f} s, "
                 f"{self.throughput_rows_s:,.0f} rows/s",
                 f"  peak RAM {format_size(self.peak_rss)} of {format_size(self.memory_limit)} "
                 f"({'within' if self.within_budget else 'OVER'} budget; predicted {format_size(self.plan.est_peak_memory)}), "
                 f"working set {format_size(self.working_peak)}",
                 f"  disk read {format_size(self.disk_read_bytes)}, written {format_size(self.disk_write_bytes)}, "
                 f"spill peak {format_size(self.spill_peak_bytes)}",
                 f"  rows read {self.rows_read:,}, trained {self.rows_trained:,} over {self.passes} pass(es)"
                 + (f", {self.duplicates_skipped:,} duplicates skipped" if self.duplicates_skipped else ""),
                 f"  GPU {'used' if self.gpu_used else 'not used'}; cost ~${self.cost_usd:.4f}"
                 + (f"; memory pressure {self.pressure_events}x, batches shrunk {self.batch_shrinks}x" if self.pressure_events else "")
                 + ("; resumed from a checkpoint" if self.resumed else "")]
        q = pva.get(self.plan.metric, {})
        if q.get("predicted") is not None and q.get("actual") is not None:
            lines.append(f"  {self.plan.metric}: predicted {q['predicted']:.4f}, actual {q['actual']:.4f}")
        if self.substitution is not None and self.substitution.approved:
            lines.append(f"  substitution: {self.substitution.requested} -> {self.substitution.approved} "
                         f"(approved by {self.substitution.approved_by} at {self.substitution.approved_at})")
        lines += [f"  note: {n}" for n in self.notes]
        return "\n".join(lines)

    def to_dict(self) -> dict:
        d = {k: v for k, v in dataclasses.asdict(self).items() if k not in ("model", "planset", "plan", "substitution")}
        d["plan"] = self.plan.to_dict()
        d["substitution"] = None if self.substitution is None else self.substitution.to_dict()
        d["predicted_vs_actual"] = self.predicted_vs_actual()
        d["within_budget"] = self.within_budget
        return d


# ----------------------------------------------------------------------------------------------- helpers
class _Reservoir:
    """A uniform sample of at most ``capacity`` holdout rows (deterministic for a seed), kept in arrays
    allocated once: memory is exactly ``capacity x features x 4`` bytes, with no transient copies."""

    def __init__(self, capacity: int, seed: int = 0):
        self.capacity, self.rng = int(capacity), np.random.default_rng(seed + 7)
        self._X: np.ndarray | None = None
        self._y: np.ndarray | None = None
        self._k: np.ndarray | None = None
        self.n = 0

    def add(self, X, y):
        m = len(X)
        if not m:
            return
        if self._X is None:
            self._X = np.empty((self.capacity, X.shape[1]), dtype=np.float32)
            self._y = None if y is None else np.empty(self.capacity, dtype=np.asarray(y).dtype)
            self._k = np.empty(self.capacity)
        k = self.rng.random(m)
        free = self.capacity - self.n
        if free > 0:                       # fill the empty slots first
            t = min(free, m)
            self._X[self.n:self.n + t], self._k[self.n:self.n + t] = X[:t], k[:t]
            if self._y is not None:
                self._y[self.n:self.n + t] = y[:t]
            self.n += t
            X, y, k = X[t:], (None if y is None else y[t:]), k[t:]
            if not len(X):
                return
        # keep the `capacity` smallest keys of (current + new): new rows replace the largest current keys
        allk = np.concatenate([self._k, k])
        keep = np.argpartition(allk, self.capacity - 1)[: self.capacity]
        new_in = keep[keep >= self.capacity] - self.capacity
        if not len(new_in):
            return
        slots = np.setdiff1d(np.arange(self.capacity), keep[keep < self.capacity], assume_unique=True)
        self._X[slots], self._k[slots] = X[new_in], k[new_in]
        if self._y is not None:
            self._y[slots] = y[new_in]

    @property
    def X(self):
        return None if self._X is None else self._X[: self.n]

    @property
    def y(self):
        return None if self._y is None else self._y[: self.n]

    def __len__(self):
        return self.n


def _cpu_seconds() -> float:
    try:
        import psutil
        p = psutil.Process()
        t = p.cpu_times()
        total = t.user + t.system
        for c in p.children(recursive=True):
            try:
                ct = c.cpu_times()
                total += ct.user + ct.system
            except psutil.Error:
                pass
        return float(total)
    except Exception:  # noqa: BLE001
        return time.process_time()


def _evaluate(learner, task, Xte, yte, n_classes) -> dict:
    if Xte is None or not len(Xte):
        return {}
    if task == "classification":
        proba = learner.predict_proba(Xte)
        return score(task, yte, proba.argmax(1), proba, n_classes)
    if task == "regression":
        return score(task, yte, learner.predict(Xte))
    if task in ("clustering", "decomposition"):
        return {primary_metric(task)[0]: float(learner.score(Xte)), "rows": len(Xte)}
    return {"flagged_share": float(learner.predict(Xte).mean()), "rows": len(Xte)}


def _adapt_chunk(gov, state: dict, planned: int) -> int:
    """Batch size after one batch: halve on a memory-pressure episode (after freeing cached memory), never below
    1/8 of the plan; grow back towards the plan after 32 calm batches."""
    chunk = state["chunk"]
    if gov.take_pressure():
        gc.collect()
        _release_arrow_memory()
        state["shrinks"] = state.get("shrinks", 0) + 1
        state["calm"] = 0
        return max(min(planned, 1024), planned // 8, chunk // 2)
    state["calm"] = state.get("calm", 0) + 1
    if chunk < planned and state["calm"] >= 32:
        state["calm"] = 0
        return min(planned, chunk * 2)
    return chunk


def _featurize_split(feat, df: pl.DataFrame, hold: np.ndarray, target, task) -> tuple:
    """(X train, y train, X holdout, y holdout). The frame is split before featurising, so neither matrix is a
    fancy-indexed copy of a bigger one; rows whose class was never seen in the profile are dropped."""
    out = []
    for sel in (~hold, hold):
        d = df if sel.all() else df.filter(pl.Series(sel))
        X = feat.transform(d)
        y = feat.target_array(d) if target else None
        del d
        if task == "classification" and y is not None:
            ok = y >= 0
            if not ok.all():
                X, y = X[ok], y[ok]
        out += [X, y]
    return tuple(out)


def _better(a, b, hib) -> bool:
    if a is None:
        return False
    if b is None:
        return True
    return a > b + 1e-6 if hib else a < b - 1e-6


def _shard_worker(args: dict):
    """Train one shard of an epoch in a worker process (distributed mode). Picklable, module-level."""
    from .resources import tree_rss
    src, feat, learner = args["src"], args["featurizer"], pickle.loads(args["learner"])
    target, task, weights = feat.target, feat.task, args["weights"]
    res = _Reservoir(args["holdout_cap"], args["seed"] + args["shard"])
    bloom = BloomFilter(args["dedupe_capacity"], 1e-4) if args["dedupe_capacity"] else None
    rows = trained = dups = 0
    peak = tree_rss()
    chunk = args["chunk_rows"]
    cols = feat.input_columns + ([target] if target else [])

    def frames():
        if args.get("frame") is not None:
            yield from (args["frame"].slice(o, chunk) for o in range(0, args["frame"].height, chunk))
        elif args.get("parts"):
            # streamed: a row-group partition is read batch by batch, never decoded whole
            import pyarrow.parquet as pq

            from ..bigdata.dataset import _polars_filter
            for part in args["parts"]:
                if part.row_groups is None:
                    files = [f for f in src.files if f.path in set(part.files)]
                    yield from src.batches(columns=cols, filter=args["filter"], batch_rows=chunk, files=files)
                    continue
                with src._open(part.files[0]) as fh:
                    pf = pq.ParquetFile(fh, pre_buffer=False)
                    names = set(pf.schema_arrow.names)
                    for rb in pf.iter_batches(batch_size=chunk, row_groups=part.row_groups, columns=[c for c in cols if c in names],
                                              use_threads=False):
                        got = pl.from_arrow(rb)
                        df = got if isinstance(got, pl.DataFrame) else got.to_frame()
                        yield _polars_filter(df, args["filter"]) if args["filter"] is not None else df
        else:
            yield from src.batches(columns=cols, filter=args["filter"], batch_rows=chunk, files=args["files"])
    for b in frames():
        rows += b.height
        if target:
            b = b.filter(pl.col(target).is_not_null())
        h = hash_rows(b)
        if bloom is not None:
            seen = bloom.insert(h)
            dups += int(seen.sum())
            b, h = b.filter(pl.Series(~seen)), h[~seen]
        hold = holdout_mask(h, args["holdout"])
        if not args["collect_holdout"]:                 # later epochs: holdout rows are skipped, not featurised
            b, hold = b.filter(pl.Series(~hold)), np.zeros(int((~hold).sum()), dtype=bool)
        Xt, yt, Xh, yh = _featurize_split(feat, b, hold, target, task)
        del b
        if args["collect_holdout"]:
            res.add(Xh, yh)
        if len(Xt):
            sw = None if weights is None or yt is None or task != "classification" else weights[yt]
            learner.partial_fit(Xt, yt, sw)
            trained += len(Xt)
        peak = max(peak, tree_rss())
    return {"learner": pickle.dumps(learner), "rows": rows, "trained": trained, "dups": dups, "peak": peak,
            "holdout": (res.X, res.y) if args["collect_holdout"] else None}


# ----------------------------------------------------------------------------------------------- the engine
class Engine:
    """See the module docstring. ``price_per_cpu_hour`` / ``price_per_gpu_hour`` override the list prices used
    for cost estimates (default: ``mlpilot.mci.price_per_hour``)."""

    def __init__(self, execution: str = "adaptive", *, max_memory: Any = None, max_disk: Any = None, accelerator: str = "cpu",
                 workers: Any = "auto", spill_dir=None, checkpoint_dir=None, cluster: str | None = None, seed: int = 0,
                 objective: str = "balanced", measure_disk: bool = True):
        if execution not in EXECUTIONS:
            raise ValueError(f"execution must be one of {EXECUTIONS}")
        if objective not in ("balanced", "accuracy", "cost", "speed"):
            raise ValueError("objective must be 'balanced', 'accuracy', 'cost' or 'speed'")
        self.execution, self.objective, self.seed, self.cluster = execution, objective, seed, cluster
        self._budget_args = dict(max_memory=max_memory, max_disk=max_disk, workers=workers, accelerator=accelerator,
                                 spill_dir=spill_dir)
        self.spill_dir = Path(spill_dir) if spill_dir else Path(tempfile.gettempdir()) / "mlpilot-spill"
        self.checkpoint_dir = Path(checkpoint_dir) if checkpoint_dir else self.spill_dir / "checkpoints"
        self.measure_disk = measure_disk
        self._res: ResourceProfile | None = None

    # -- resources & budget -------------------------------------------------------------------------
    def resources(self, *, refresh: bool = False) -> ResourceProfile:
        if self._res is None or refresh:
            self._res = resource_profile(self.spill_dir, measure_disk=self.measure_disk)
        return self._res

    def budget(self) -> Budget:
        return Budget(**self._budget_args).resolve(self.resources())

    def allowed_modes(self) -> set:
        gpu_ok = self._budget_args["accelerator"] in ("gpu", "auto") and (self._budget_args["accelerator"] == "gpu"
                                                                          or self.resources().has_gpu)
        return {"adaptive": {"in_memory", "streaming", "out_of_core", "distributed"} | ({"hybrid"} if gpu_ok else set()),
                "zerogpu": {"in_memory", "streaming", "out_of_core"},
                "hybrid": {"hybrid", "in_memory", "streaming", "out_of_core"},
                "distributed": {"distributed", "out_of_core"},
                "in_memory": {"in_memory"}, "streaming": {"streaming"}, "out_of_core": {"out_of_core"}}[self.execution]

    def _duckdb(self):
        import duckdb
        b = self.budget()
        b.spill_path.mkdir(parents=True, exist_ok=True)
        con = duckdb.connect()
        con.execute(f"SET memory_limit='{max(64, int(b.working_bytes * 0.6 / 1e6))}MB'")
        con.execute(f"SET temp_directory='{str(b.spill_path / 'duckdb').replace(chr(92), '/')}'")
        con.execute(f"SET max_temp_directory_size='{max(1, int(b.disk_bytes / 1e6))}MB'")
        con.execute(f"SET threads={b.worker_count}")
        con.execute("SET preserve_insertion_order=false")
        return con

    # -- profile & plan -------------------------------------------------------------------------------
    def profile(self, data, target: str | None = None, *, level: str = "sample", **kw) -> DataProfile:
        b = self.budget()
        kw.setdefault("workers", b.worker_count if level == "full" and self.execution in ("distributed", "adaptive") else 1)
        return profile_data(as_source(data), target, level=level, memory_limit=f"{max(64, int(b.working_bytes * 0.5 / 1e6))}MB",
                            temp_dir=str(b.spill_path / "duckdb"), **kw)

    def plan(self, data, target: str | None = None, *, algorithm: str = "auto", task: str = "auto", objective: str | None = None,
             filter=None, columns=None, epochs: int | None = None, pilot: bool = True, pilot_rows: int = 40_000,
             profile_level: str = "sample", dedupe: bool = False, holdout: float = 0.1, hash_dims: int = 32,
             class_weight: str | None = None) -> PlanSet:
        """Profile the data and return candidate plans with the recommended one (no training on the full data)."""
        src = as_source(data)
        prof = self.profile(src, target, level=profile_level, task=task if task in ("auto", "classification", "regression") else "auto",
                            filter=filter, columns=columns)
        utask = task if (target is None and task not in ("auto",)) else None
        if target is None and utask is None:
            utask = "anomaly"
        kw = dict(objective=objective or self.objective, filter=filter, epochs=epochs, pilot_enabled=pilot, pilot_rows=pilot_rows,
                  holdout=holdout, hash_dims=hash_dims, dedupe=dedupe, task=utask, class_weight=class_weight)
        ps = build_plans(self, src, prof, algorithm=algorithm, **kw)
        if algorithm != "auto":
            sub = propose_substitution(ps, algorithm)
            if sub is not None:
                alts = [a for a in DEFAULT_ALTERNATIVES.get(ps.profile.task or utask or "", []) if a != algorithm]
                ps = build_plans(self, src, prof, algorithm="auto", candidates=[algorithm, *alts], **kw)
                ps.substitution = propose_substitution(ps, algorithm)
                if ps.substitution is not None and ps.substitution.alternatives:
                    ps.recommended = ps.substitution.alternatives[0]["plan"]
                    ps.why = "best alternative to the requested algorithm - needs your approval"
        return ps

    # -- fit -----------------------------------------------------------------------------------------
    def fit(self, data, target: str | None = None, *, algorithm: str = "auto", plan: PlanSet | str | None = None,
            approve_substitution: str | None = None, task: str = "auto", objective: str | None = None, filter=None, columns=None,
            epochs: int | None = None, early_stopping: int = 2, holdout: float = 0.1, dedupe: bool = False, resume: bool = False,
            checkpoint_every: int = 20, checkpoint_seconds: float = 30.0, pilot: bool = True, pilot_rows: int = 40_000, profile_level: str = "sample",
            class_weight: str | None = None, _fail_after_batches: int | None = None) -> EngineResult:
        """Plan (unless ``plan`` is given) and run. ``plan`` may be a :class:`PlanSet` (its recommended plan) or a
        plan name from a PlanSet passed as ``planset``-style string together with ``algorithm``."""
        t_start = time.perf_counter()
        timeline: list = []
        src = as_source(data)
        if isinstance(plan, PlanSet):
            ps = plan
        else:
            ps = self.plan(src, target, algorithm=algorithm, task=task, objective=objective, filter=filter, columns=columns,
                           epochs=epochs, pilot=pilot, pilot_rows=pilot_rows, profile_level=profile_level, dedupe=dedupe,
                           holdout=holdout, class_weight=class_weight)
        timeline.append({"stage": "profile + plan", "seconds": round(time.perf_counter() - t_start, 3)})
        sub = ps.substitution
        if sub is not None and not sub.approved:
            if approve_substitution is None:
                raise SubstitutionRequired(sub)
            sub.approve(approve_substitution)
        chosen_name = sub.approved if sub is not None and sub.approved else (plan if isinstance(plan, str) else ps.recommended)
        if chosen_name is None:
            raise MemoryBudgetExceeded("no execution plan fits this budget:\n" + ps.summary())
        chosen = ps.get(chosen_name)
        if not chosen.fits:
            raise MemoryBudgetExceeded(f"plan {chosen.name} does not fit: {'; '.join(chosen.reasons)}")
        b = ps.budget
        feat = ps.featurizer
        prof = ps.profile
        task_ = prof.task or ("anomaly" if chosen.algorithm == "anomaly" else get_algorithm(chosen.algorithm).tasks[0])
        n_classes = len(prof.classes) if prof.classes else None
        weights = class_weights(prof.class_counts, prof.classes, class_weight)
        tc = prof.columns.get(prof.target) if prof.target else None
        y_mean = float(tc.mean) if tc is not None and tc.mean is not None and task_ == "regression" else 0.0
        y_std = float(tc.std) if tc is not None and tc.std and task_ == "regression" else 1.0
        use_gpu = chosen.accelerator == "gpu"
        params = {"n_clusters": 8} if task_ == "clustering" else {}
        learner = make_learner(chosen.algorithm, task_, prof.classes, n_features=feat.n_features, seed=self.seed,
                               workers=b.worker_count if chosen.mode != "distributed" else 1, use_gpu=use_gpu,
                               y_mean=y_mean, y_std=y_std, params=params)
        key = hashlib.sha256(json.dumps([src.fingerprint(), prof.target, chosen.name, self.seed, feat.feature_names_,
                                         str(filter)], default=str).encode()).hexdigest()[:16]
        self.checkpoint_dir.mkdir(parents=True, exist_ok=True)
        ckpt = self.checkpoint_dir / f"{key}.ckpt"
        b.spill_path.mkdir(parents=True, exist_ok=True)
        run_spill = b.spill_path / f"run-{key}"
        run_spill.mkdir(parents=True, exist_ok=True)
        ctx = dict(src=src, ps=ps, plan=chosen, feat=feat, learner=learner, task=task_, n_classes=n_classes, weights=weights,
                   filter=filter, holdout=holdout, dedupe=dedupe, epochs=epochs or chosen.passes, early_stopping=early_stopping,
                   ckpt=ckpt, resume=resume, checkpoint_every=checkpoint_every, checkpoint_seconds=checkpoint_seconds, fail_after=_fail_after_batches, spill=run_spill,
                   hib=ps.higher_is_better, metric=ps.metric)
        meter = IOMeter(b.spill_path, b.disk_bytes).start()
        cpu0 = _cpu_seconds()
        t_run = time.perf_counter()
        with MemoryGovernor(b.memory_bytes) as gov:
            ctx["gov"], ctx["meter"] = gov, meter
            if chosen.mode == "in_memory":
                out = self._run_in_memory(ctx)
            elif chosen.mode == "out_of_core":
                out = self._run_external(ctx)
            elif chosen.mode == "distributed":
                out = self._run_distributed(ctx)
            else:
                out = self._run_streaming(ctx)
        meter.stop()
        runtime = time.perf_counter() - t_run
        cpu = _cpu_seconds() - cpu0
        timeline += out.pop("timeline")
        model = ZeroGPUModel(feat, out["learner"], algorithm=chosen.algorithm, task=task_, target=prof.target,
                             metrics=out["metrics"], plan=chosen.name)
        hours = runtime / 3600
        workers = chosen.workers
        cost = hours * (price_per_hour(cpus=workers, ram_gb=b.memory_bytes / 1e9) + (price_per_hour(gpus=1) if use_gpu else 0))
        try:
            import shutil
            shutil.rmtree(run_spill, ignore_errors=True)
        except Exception:  # noqa: BLE001
            pass
        if ckpt.exists() and not out.get("keep_checkpoint"):
            ckpt.unlink()
        rows_read = out["rows_read"]
        notes = list(chosen.notes) + out.get("notes", [])
        if use_gpu and not self.resources().has_gpu:
            notes.append("planned for GPU but none was found: ran on CPU")
        return EngineResult(model=model, plan=chosen, metrics=out["metrics"], history=out["history"], runtime_s=runtime,
                            cpu_seconds=cpu, peak_rss=gov.peak, working_peak=gov.working_peak, memory_limit=b.memory_bytes,
                            pressure_events=gov.pressure_events, batch_shrinks=out.get("shrinks", 0),
                            disk_read_bytes=meter.read_bytes, disk_write_bytes=meter.write_bytes, spill_peak_bytes=meter.spill_peak,
                            rows_read=rows_read, rows_trained=out["rows_trained"], holdout_rows=out["holdout_rows"],
                            duplicates_skipped=out.get("dups", 0), passes=out["passes"],
                            throughput_rows_s=rows_read / max(runtime, 1e-6), cost_usd=cost,
                            gpu_used=use_gpu and self.resources().has_gpu, resumed=out.get("resumed", False),
                            checkpoint=str(ckpt) if out.get("keep_checkpoint") else None, timeline=timeline, planset=ps,
                            substitution=sub, notes=notes)

    # -- execution strategies ------------------------------------------------------------------------
    def _stream(self, ctx, *, chunk_rows: int, skip_rows: int = 0, bloom=None, state=None, collect_holdout: bool = True):
        """Featurised (X, y, weights, holdout X, holdout y, rows) chunks of the source, after dedupe and holdout split."""
        src, feat, prof = ctx["src"], ctx["feat"], ctx["ps"].profile
        cols = feat.input_columns + ([prof.target] if prof.target else [])
        seen_rows = 0
        for b in src.batches(columns=cols, filter=ctx["filter"], batch_rows=ctx["plan"].batch_rows):
            if seen_rows + b.height <= skip_rows:
                seen_rows += b.height
                if bloom is not None:               # replay the filter so dedupe decisions match the first run
                    t = b.filter(pl.col(prof.target).is_not_null()) if prof.target else b
                    bloom.insert(hash_rows(t))
                continue
            if seen_rows < skip_rows:
                cut = skip_rows - seen_rows
                if bloom is not None:
                    t = b.slice(0, cut)
                    t = t.filter(pl.col(prof.target).is_not_null()) if prof.target else t
                    bloom.insert(hash_rows(t))
                b = b.slice(cut)
                seen_rows = skip_rows
            for off in range(0, b.height, state["chunk"] if state else chunk_rows):
                size = state["chunk"] if state else chunk_rows
                c = b.slice(off, size)
                n_raw = c.height
                if prof.target:
                    c = c.filter(pl.col(prof.target).is_not_null())
                h = hash_rows(c)
                dups = 0
                if bloom is not None:
                    s = bloom.insert(h)
                    dups = int(s.sum())
                    c, h = c.filter(pl.Series(~s)), h[~s]
                hold = holdout_mask(h, ctx["holdout"])
                if not collect_holdout:               # holdout rows are never trained on: skip featurising them
                    c, hold = c.filter(pl.Series(~hold)), np.zeros(int((~hold).sum()), dtype=bool)
                Xt, yt, Xh, yh = _featurize_split(feat, c, hold, prof.target, ctx["task"])
                del c
                sw = None if ctx["weights"] is None or yt is None or ctx["task"] != "classification" else ctx["weights"][yt]
                yield Xt, yt, sw, Xh, yh, n_raw, dups
            seen_rows += b.height

    def _save_ckpt(self, path: Path, state: dict):
        tmp = path.with_suffix(".tmp")
        with open(tmp, "wb") as fh:                     # streamed: no in-memory copy of the state
            pickle.dump(state, fh, protocol=pickle.HIGHEST_PROTOCOL)
        tmp.replace(path)

    def _run_streaming(self, ctx) -> dict:
        plan, gov, task = ctx["plan"], ctx["gov"], ctx["task"]
        learner = ctx["learner"]
        state = {"epoch": 0, "rows_done": 0, "history": [], "best": None, "best_learner": None, "bad": 0,
                 "res": _Reservoir(plan.holdout_rows, self.seed), "rows_read": 0, "trained": 0, "dups": 0, "shrinks": 0,
                 "chunk": max(256, plan.batch_rows)}
        resumed = False
        if ctx["resume"] and ctx["ckpt"].exists():
            saved = pickle.loads(ctx["ckpt"].read_bytes())
            state.update(saved)
            learner = state.pop("learner")
            resumed = True
        timeline = []
        batches = 0
        last_ckpt = time.monotonic()
        while state["epoch"] < ctx["epochs"]:
            t_ep = time.perf_counter()
            # a fresh filter every pass; on resume the skipped rows are replayed into it, so every pass and every
            # resumed run keeps exactly the same first occurrences
            bloom = BloomFilter(max(1000, ctx["ps"].profile.rows or 1_000_000), 1e-4) if ctx["dedupe"] else None
            collect = state["epoch"] == 0
            gen = self._stream(ctx, chunk_rows=state["chunk"], skip_rows=state["rows_done"], bloom=bloom, state=state,
                               collect_holdout=collect)
            for Xt, yt, sw, Xh, yh, n_raw, dups in gen:
                state["rows_read"] += n_raw
                state["rows_done"] += n_raw
                state["dups"] += dups
                if collect:
                    state["res"].add(Xh, yh)
                if len(Xt):
                    learner.partial_fit(Xt, yt, sw)
                    state["trained"] += len(Xt)
                batches += 1
                state["chunk"] = _adapt_chunk(gov, state, plan.batch_rows)
                ctx["meter"].sample_spill()
                # every `checkpoint_every` batches, but not more often than `checkpoint_seconds`: a checkpoint holds
                # the holdout too, and small batches would otherwise rewrite it many times a minute
                due = batches % ctx["checkpoint_every"] == 0 and time.monotonic() - last_ckpt >= ctx.get("checkpoint_seconds", 0)
                if due or (ctx["fail_after"] and batches == ctx["fail_after"]):
                    self._save_ckpt(ctx["ckpt"], {**state, "learner": learner})
                    last_ckpt = time.monotonic()
                if ctx["fail_after"] and batches == ctx["fail_after"] and not resumed:
                    raise _InjectedFailure(f"injected failure after {batches} chunks (checkpoint saved)")
                if gov.exceeded:
                    self._save_ckpt(ctx["ckpt"], {**state, "learner": learner})
                    gov.check("(checkpoint saved: resume with resume=True and a larger budget or fewer workers)")
            res = state["res"]
            m = _evaluate(learner, task, res.X, res.y, ctx["n_classes"]) if task in ("classification", "regression", "clustering",
                                                                                        "decomposition") else {}
            val = m.get(ctx["metric"])
            state["history"].append({"epoch": state["epoch"], "seconds": round(time.perf_counter() - t_ep, 3), **m})
            timeline.append({"stage": f"pass {state['epoch'] + 1}", "seconds": round(time.perf_counter() - t_ep, 3)})
            if _better(val, state["best"], ctx["hib"]):
                state["best"], state["best_learner"], state["bad"] = val, pickle.dumps(learner), 0
            elif val is not None:
                state["bad"] += 1
            state["epoch"] += 1
            state["rows_done"] = 0
            if ctx["early_stopping"] and state["bad"] >= ctx["early_stopping"]:
                break
        if state["best_learner"] is not None:
            learner = pickle.loads(state["best_learner"])
        learner.finalize()
        res = state["res"]
        if task == "anomaly":
            m = {"flagged_share": float(learner.predict(res.X).mean()), "rows": len(res)} if len(res) else {}
        else:
            m = _evaluate(learner, task, res.X, res.y, ctx["n_classes"])
        return {"learner": learner, "metrics": m, "history": state["history"], "rows_read": state["rows_read"],
                "rows_trained": state["trained"], "holdout_rows": len(res), "passes": state["epoch"], "dups": state["dups"],
                "shrinks": state["shrinks"], "resumed": resumed, "timeline": timeline}

    def _run_in_memory(self, ctx) -> dict:
        plan, src, feat, prof, task = ctx["plan"], ctx["src"], ctx["feat"], ctx["ps"].profile, ctx["task"]
        t = time.perf_counter()
        cols = feat.input_columns + ([prof.target] if prof.target else [])
        if plan.train_rows:
            df = src.block_sample(int(plan.train_rows / (1 - ctx["holdout"])), seed=self.seed, columns=cols, filter=ctx["filter"])
        else:
            df = pl.concat(list(src.batches(columns=cols, filter=ctx["filter"], batch_rows=plan.batch_rows)), how="diagonal_relaxed")
        rows_read = df.height
        if prof.target:
            df = df.filter(pl.col(prof.target).is_not_null())
        dups = 0
        if ctx["dedupe"]:
            before = df.height
            df = df.unique(keep="first", maintain_order=True)
            dups = before - df.height
        hold = holdout_mask(hash_rows(df), ctx["holdout"])
        Xt, yt, Xh, yh = _featurize_split(feat, df, hold, prof.target, task)
        del df
        gc.collect()
        load_s = time.perf_counter() - t
        ctx["gov"].check("while loading the data")
        sw = None if ctx["weights"] is None or yt is None or task != "classification" else ctx["weights"][yt]
        t2 = time.perf_counter()
        learner = ctx["learner"]
        spec = get_algorithm(plan.algorithm)
        if spec.family == "incremental":
            for _ in range(ctx["epochs"]):
                for i in range(0, len(Xt), plan.batch_rows):
                    learner.partial_fit(Xt[i:i + plan.batch_rows], None if yt is None else yt[i:i + plan.batch_rows],
                                        None if sw is None else sw[i:i + plan.batch_rows])
            learner.finalize()
        else:
            learner.fit(Xt, yt, sample_weight=sw)
        ctx["gov"].check("while training")
        if len(Xh) > plan.holdout_rows:
            idx = np.random.default_rng(self.seed).choice(len(Xh), plan.holdout_rows, replace=False)
            Xh, yh = Xh[idx], (None if yh is None else yh[idx])
        m = _evaluate(learner, task, Xh, yh, ctx["n_classes"])
        return {"learner": learner, "metrics": m, "history": [], "rows_read": rows_read, "rows_trained": len(Xt),
                "holdout_rows": len(Xh), "passes": 1, "dups": dups, "timeline": [
                    {"stage": "load + featurize", "seconds": round(load_s, 3)}, {"stage": "train", "seconds": round(time.perf_counter() - t2, 3)}]}

    def _run_external(self, ctx) -> dict:
        plan, task, gov = ctx["plan"], ctx["task"], ctx["gov"]
        learner = ctx["learner"]
        res = _Reservoir(plan.holdout_rows, self.seed)
        counters = {"rows_read": 0, "trained": 0, "dups": 0, "iter": 0, "shrinks": 0}
        state = {"chunk": max(1024, plan.batch_rows)}
        prof = ctx["ps"].profile

        def batches():
            first = counters["iter"] == 0
            counters["iter"] += 1
            bloom = BloomFilter(max(1000, prof.rows or 1_000_000), 1e-4) if ctx["dedupe"] else None
            for Xt, yt, sw, Xh, yh, n_raw, dups in self._stream(ctx, chunk_rows=state["chunk"], bloom=bloom, state=state,
                                                                              collect_holdout=first):
                if first:
                    counters["rows_read"] += n_raw
                    counters["trained"] += len(Xt)
                    counters["dups"] += dups
                    res.add(Xh, yh)
                state["shrinks"] = counters["shrinks"]
                state["chunk"] = _adapt_chunk(gov, state, plan.batch_rows)
                counters["shrinks"] = state["shrinks"]
                ctx["meter"].sample_spill()
                gov.check("while building external-memory pages")
                if len(Xt):
                    yield Xt, yt, sw
        resumed = False
        init = None
        done_rounds = 0
        if ctx["resume"] and ctx["ckpt"].exists():
            saved = pickle.loads(ctx["ckpt"].read_bytes())
            init, done_rounds, resumed = saved["booster"], saved["rounds"], True

        def on_round(i, booster):
            gov.check("while boosting")
            ctx["meter"].sample_spill()
            if (i + 1) % 10 == 0 or (ctx["fail_after"] and i + 1 == ctx["fail_after"]):
                self._save_ckpt(ctx["ckpt"], {"booster": booster.save_raw("ubj"), "rounds": done_rounds + i + 1})
            if ctx["fail_after"] and i + 1 == ctx["fail_after"] and not resumed:
                raise _InjectedFailure(f"injected failure after {i + 1} boosting rounds (checkpoint saved)")
        t = time.perf_counter()
        init_booster = None
        if init is not None:
            import xgboost as xgb
            init_booster = xgb.Booster()
            init_booster.load_model(bytearray(init))
        learner.fit_external(batches, str(ctx["spill"] / "xgb"), eval_set=lambda: (res.X, res.y) if len(res) else None,
                             on_round=on_round, init_booster=init_booster, rounds=max(1, learner.rounds - done_rounds))
        m = _evaluate(learner, task, res.X, res.y, ctx["n_classes"])
        hist = [{"round": i, **{k: float(v[i]) for k, v in learner.history.items()}}
                for i in range(len(next(iter(learner.history.values()), [])))]
        return {"learner": learner, "metrics": m, "history": hist, "rows_read": counters["rows_read"],
                "rows_trained": counters["trained"], "holdout_rows": len(res), "passes": 2, "dups": counters["dups"],
                "shrinks": counters["shrinks"], "resumed": resumed,
                "timeline": [{"stage": "pages + boosting", "seconds": round(time.perf_counter() - t, 3)}],
                "notes": [f"best round {getattr(learner.booster, 'best_iteration', None)}"]}

    def _run_distributed(self, ctx) -> dict:
        plan, src, feat, task = ctx["plan"], ctx["src"], ctx["feat"], ctx["task"]
        W = plan.workers
        learner = ctx["learner"]
        prof = ctx["ps"].profile
        if src.in_memory:
            n = src.frame.height
            shards = [{"frame": src.frame.slice(i * (n // W + 1), n // W + 1)} for i in range(W)]
        elif len(src.files) >= W:
            shards = [{"files": src.files[i::W]} for i in range(W)]
        else:
            # at least two partitions per worker, so a single big file is still shared by every worker
            parts = src.partitions(max(8 * 1024 ** 2, min(plan.partition_bytes, src.disk_bytes // (2 * W))))
            shards = [{"parts": parts[i::W]} for i in range(W)]
        shards = [s for s in shards if any(v is not None and (len(v) if not isinstance(v, pl.DataFrame) else v.height) for v in s.values())]
        if self.cluster:
            from ..bigdata.executor import DaskExecutor
            ex: Any = DaskExecutor(len(shards), address=self.cluster)
        else:
            from ..bigdata.executor import LocalExecutor
            ex = LocalExecutor(len(shards), processes=True)
        history, timeline = [], []
        totals = {"rows": 0, "trained": 0, "dups": 0}
        hold_X: list = []
        hold_y: list = []
        best, best_l, bad = None, None, 0
        dedupe_cap = (max(1000, (prof.rows or 1_000_000) // len(shards)) if ctx["dedupe"] else 0)
        epochs_done = 0
        try:
            for epoch in range(ctx["epochs"]):
                t = time.perf_counter()
                blob = pickle.dumps(learner)
                args = [{"src": src if not s.get("frame") is not None else None, "featurizer": feat, "learner": blob,
                         "weights": ctx["weights"], "holdout": ctx["holdout"], "filter": ctx["filter"],
                         "chunk_rows": plan.batch_rows, "collect_holdout": epoch == 0,
                         "holdout_cap": max(100, plan.holdout_rows // len(shards)), "seed": self.seed, "shard": i,
                         "dedupe_capacity": dedupe_cap, **s} for i, s in enumerate(shards)]
                outs = ex.map(_shard_worker, args, retries=1)
                learners = [pickle.loads(o["learner"]) for o in outs]
                trained = [max(1, o["trained"]) for o in outs]
                learner = merge_learners(learners, trained)
                totals["rows"] += sum(o["rows"] for o in outs)
                totals["trained"] += sum(o["trained"] for o in outs)
                totals["dups"] += sum(o["dups"] for o in outs)
                ctx["gov"].peak = max(ctx["gov"].peak, max(o["peak"] for o in outs))
                if epoch == 0:
                    for o in outs:
                        hx, hy = o["holdout"]
                        if hx is not None:
                            hold_X.append(hx)
                            if hy is not None:
                                hold_y.append(hy)
                    Xh = np.vstack(hold_X) if hold_X else None          # stacked once, reused every pass
                    yh = np.concatenate(hold_y) if hold_y else None
                    hold_X, hold_y = ([Xh] if Xh is not None else []), ([yh] if yh is not None else [])
                m = _evaluate(learner, task, Xh, yh, ctx["n_classes"])
                val = m.get(ctx["metric"])
                history.append({"epoch": epoch, "seconds": round(time.perf_counter() - t, 3), "workers": len(shards), **m})
                timeline.append({"stage": f"pass {epoch + 1} on {len(shards)} workers", "seconds": round(time.perf_counter() - t, 3)})
                epochs_done += 1
                if _better(val, best, ctx["hib"]):
                    best, best_l, bad = val, pickle.dumps(learner), 0
                elif val is not None:
                    bad += 1
                ctx["gov"].check("in distributed training")
                if ctx["early_stopping"] and bad >= ctx["early_stopping"]:
                    break
        finally:
            ex.shutdown()
        if best_l is not None:
            learner = pickle.loads(best_l)
        Xh = np.vstack(hold_X) if hold_X else None
        yh = np.concatenate(hold_y) if hold_y else None
        m = _evaluate(learner, task, Xh, yh, ctx["n_classes"])
        notes = [f"data-parallel training on {len(shards)} worker processes with weighted parameter averaging after every pass"]
        if ctx["dedupe"]:
            notes.append("duplicates are removed within each worker's shard (a row repeated across shards is kept)")
        return {"learner": learner, "metrics": m, "history": history, "rows_read": totals["rows"], "rows_trained": totals["trained"],
                "holdout_rows": 0 if Xh is None else len(Xh), "passes": epochs_done, "dups": totals["dups"], "timeline": timeline,
                "notes": notes}

    # -- inference & data operations -------------------------------------------------------------------
    def predict(self, model: ZeroGPUModel | EngineResult, data, output: str | None = None, *, filter=None, keep=None,
                proba: bool = True, batch_rows: int | None = None) -> str | pl.DataFrame:
        """Score ``data`` batch by batch. With ``output`` (a Parquet path) nothing is held in memory beyond one
        batch; without it the scores come back as a frame (use for data that fits)."""
        import pyarrow.parquet as pq
        model = model.model if isinstance(model, EngineResult) else model
        src = as_source(data)
        b = self.budget()
        br = batch_rows or int(min(1_000_000, max(4096, b.working_bytes * 0.2 / (model.featurizer.bytes_per_row() * 3 + 256))))
        cols = list(dict.fromkeys(model.featurizer.input_columns + list(keep or [])))
        writer, frames = None, []
        try:
            for batch in src.batches(columns=cols, filter=filter, batch_rows=br):
                X = model.featurizer.transform(batch)
                out = batch.select(keep) if keep else pl.DataFrame()
                if model.task == "classification":
                    p = model.learner.predict_proba(X)
                    out = out.with_columns(pl.Series("prediction", [str(c) for c in model.featurizer.decode(p.argmax(1))]))
                    if proba:
                        if p.shape[1] == 2:
                            out = out.with_columns(pl.Series("probability", p[:, 1].astype(np.float64)))
                        else:
                            out = out.with_columns([pl.Series(f"p_{c}", p[:, i].astype(np.float64)) for i, c in enumerate(model.classes)])
                elif model.task == "anomaly":
                    out = out.with_columns(pl.Series("anomaly_score", model.learner.score_samples(X)),
                                           pl.Series("is_anomaly", model.learner.predict(X)))
                elif model.task == "decomposition":
                    Z = model.learner.predict(X)
                    out = out.with_columns([pl.Series(f"pc{i + 1}", Z[:, i]) for i in range(Z.shape[1])])
                else:
                    out = out.with_columns(pl.Series("prediction", np.asarray(model.learner.predict(X), dtype=np.float64)))
                if output:
                    tbl = out.to_arrow()
                    if writer is None:
                        Path(output).parent.mkdir(parents=True, exist_ok=True)
                        writer = pq.ParquetWriter(output, tbl.schema, compression="zstd")
                    writer.write_table(tbl)
                else:
                    frames.append(out)
        finally:
            if writer is not None:
                writer.close()
        return output if output else (pl.concat(frames) if frames else pl.DataFrame())

    def sql(self, query: str, data=None, *, tables: dict | None = None, output: str | None = None) -> pl.DataFrame | str:
        """Out-of-core SQL with DuckDB inside the budget (memory limit, spill directory, spill cap, threads).
        ``data`` is registered as table ``data``; ``tables`` maps more names to inputs."""
        con = self._duckdb()
        try:
            for name, d in {**({"data": data} if data is not None else {}), **(tables or {})}.items():
                s = as_source(d)
                if s.in_memory:
                    con.register(name, s.frame.to_arrow())
                else:
                    con.execute(f'CREATE VIEW "{name}" AS SELECT * FROM {s.duckdb_table()}')
            if output:
                out = str(output).replace("\\", "/")
                con.execute(f"COPY ({query}) TO '{out}' (FORMAT parquet, COMPRESSION zstd)")
                return output
            # a relation's Arrow table is zero-copy; the DB-API result (con.execute) copies the rows once more
            rel = con.sql(query)
            fetch = next(getattr(rel, m) for m in ("to_arrow_table", "arrow", "fetch_arrow_table") if hasattr(rel, m))
            df = pl.from_arrow(fetch())
            return df if isinstance(df, pl.DataFrame) else df.to_frame()
        finally:
            con.close()

    def aggregate(self, data, by: list, aggs: dict, *, output: str | None = None) -> pl.DataFrame | str:
        """Group-by aggregates out of core: ``aggs={"amount": ["sum", "mean", "max"], "*": ["count"]}``."""
        parts = []
        for col, fns in aggs.items():
            for fn in ([fns] if isinstance(fns, str) else fns):
                parts.append("count(*) AS n" if col == "*" else f'{fn}("{col}") AS "{fn}_{col}"')
        keys = ", ".join(f'"{c}"' for c in by)
        return self.sql(f"SELECT {keys}, {', '.join(parts)} FROM data GROUP BY {keys}", data, output=output)

    def dedupe(self, data, output: str, *, subset=None, method: str = "auto"):
        """Remove duplicate rows into ``output``: exact (DuckDB, spilling) when it fits, else a Bloom filter."""
        from .reduction import dedupe
        b = self.budget()
        return dedupe(data, output, subset=subset, method=method, memory_limit=f"{max(64, int(b.working_bytes * 0.6 / 1e6))}MB",
                      temp_dir=str(b.spill_path / "duckdb"), max_disk=f"{max(1, int(b.disk_bytes / 1e6))}MB")

