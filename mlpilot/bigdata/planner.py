"""Execution planner: choose local, Dask, Ray or Spark - and the partition, batch and worker sizes - from
the data *and* the work, not file size alone.

Inputs considered: total bytes, file count and size spread, modality (decoding expands images ~10x,
audio ~10x, video ~50x, Parquet ~3x, CSV ~1.5x in memory), operation (row-wise map, aggregation,
join / shuffle, model inference, training), installed back-ends and whether a cluster is reachable,
RAM, cores, GPUs, an optional deadline and a cost budget.
"""

from __future__ import annotations

import dataclasses
import importlib.util
import os

from .memory import format_size, parse_size, resources

EXPANSION = {"parquet": 3.0, "ipc": 1.2, "orc": 3.0, "csv": 1.5, "ndjson": 1.5, "avro": 2.0,
             "image": 10.0, "audio": 10.0, "video": 50.0, "text": 2.0, "other": 2.0}
# operations: (relative CPU cost per GB, needs shuffle, GPU-friendly)
OPERATIONS = {"map": (1.0, False, False), "filter": (0.5, False, False), "profile": (1.0, False, False),
              "aggregate": (1.5, True, False), "join": (3.0, True, False), "sort": (2.5, True, False),
              "embed": (20.0, False, True), "inference": (10.0, False, True), "decode": (5.0, False, False),
              "train": (30.0, True, True), "transcribe": (200.0, False, True)}
# rough single-core throughput (GB per hour) of a cost-1.0 operation
BASE_GB_PER_CORE_HOUR = 40.0


def _installed(m: str) -> bool:
    return importlib.util.find_spec(m) is not None


def available_backends() -> dict:
    """Which back-ends can run here, and whether a cluster address is configured."""
    return {"local": True,
            "dask": _installed("dask") and _installed("distributed"),
            "ray": _installed("ray"),
            "spark": _installed("pyspark"),
            "dask_cluster": bool(os.environ.get("DASK_SCHEDULER_ADDRESS")),
            "ray_cluster": bool(os.environ.get("RAY_ADDRESS")),
            "spark_cluster": bool(os.environ.get("SPARK_MASTER") or os.environ.get("SPARK_REMOTE"))}


@dataclasses.dataclass
class ExecutionPlan:
    backend: str
    workers: int
    partition_bytes: int
    batch_rows: int
    in_memory: bool
    use_gpu: bool
    est_working_set: int
    est_hours: float
    est_cost: float | None
    reasons: list

    def summary(self) -> str:
        cost = f", ~${self.est_cost:.2f}" if self.est_cost is not None else ""
        lines = [f"plan: {self.backend} with {self.workers} worker(s), partitions {format_size(self.partition_bytes)}, "
                 f"batches {self.batch_rows:,} rows, {'GPU' if self.use_gpu else 'CPU'}, "
                 f"{'in memory' if self.in_memory else 'streaming / out-of-core'}, est. {self.est_hours * 60:.1f} min{cost}"]
        lines += [f"  - {r}" for r in self.reasons]
        return "\n".join(lines)

    def __repr__(self) -> str:
        return self.summary()

    def to_dict(self) -> dict:
        return dataclasses.asdict(self)


def plan(dataset=None, *, operation: str = "map", total_bytes: int | None = None, modality: str | None = None,
         n_files: int | None = None, memory_limit=None, workers="auto", backend: str = "auto", deadline_hours: float | None = None,
         cost_per_core_hour: float | None = None, prefer: str | None = None) -> ExecutionPlan:
    """Plan a job. ``dataset``: a ``BigDataset`` (or give ``total_bytes`` / ``modality`` / ``n_files``)."""
    res = resources()
    reasons: list = []
    avail = available_backends()
    total = total_bytes if total_bytes is not None else (dataset.total_bytes if dataset is not None else 0)
    files = n_files if n_files is not None else (len(dataset.files) if dataset is not None else 1)
    mod = modality or (dataset.modality if dataset is not None else "tabular")
    fmt_mix = dataset.formats if dataset is not None else {}
    dominant = max(fmt_mix, key=lambda k: fmt_mix[k]) if fmt_mix else ("parquet" if mod == "tabular" else mod)
    expansion = EXPANSION.get(dominant, 2.0)
    working = int(total * expansion)
    cost_factor, shuffle, gpu_friendly = OPERATIONS.get(operation, (1.0, False, False))
    ram = parse_size(memory_limit) or int((res.get("available_ram") or 8 * 1024 ** 3) * 0.7)
    cores = res["cpus"]
    gpus = res.get("gpus") or []
    use_gpu = gpu_friendly and bool(gpus)
    in_memory = working < ram * 0.5
    reasons.append(f"{format_size(total)} on storage in {files} file(s), dominant format {dominant}: about "
                   f"{format_size(working)} once decoded (x{expansion:g}); memory budget {format_size(ram)}")
    cluster = [b for b in ("ray", "dask", "spark") if avail.get(f"{b}_cluster") and avail.get(b)]
    if backend != "auto":
        chosen = backend
        reasons.append(f"backend '{backend}' requested")
    elif prefer and avail.get(prefer):
        chosen = prefer
        reasons.append(f"preferred backend '{prefer}' is installed")
    elif cluster:
        chosen = cluster[0]
        reasons.append(f"a {chosen} cluster is configured ({'RAY_ADDRESS' if chosen == 'ray' else 'DASK_SCHEDULER_ADDRESS' if chosen == 'dask' else 'SPARK_MASTER'})")
    elif in_memory and total < 2 * 1024 ** 3:
        chosen = "local"
        reasons.append("fits comfortably in memory on this machine: local execution has the least overhead")
    elif mod == "tabular" and shuffle and avail["spark"]:
        chosen = "spark"
        reasons.append(f"tabular {operation} needs a shuffle: Spark's SQL engine handles large shuffles best")
    elif mod in ("image", "audio", "video", "text", "multimodal") and avail["ray"]:
        chosen = "ray"
        reasons.append(f"{mod} decoding / {operation} is per-item and possibly GPU-bound: Ray streams batches to CPU and GPU workers")
    elif avail["dask"]:
        chosen = "dask"
        reasons.append("larger than memory: Dask processes partitions in parallel with spilling")
    elif avail["ray"]:
        chosen = "ray"
        reasons.append("larger than memory: Ray streams partitions to parallel workers")
    else:
        chosen = "local"
        reasons.append("no distributed back-end installed: local streaming execution in bounded memory "
                       "(pip install 'dataspoof-mlpilot[distributed]' for Dask / Ray)")
    if chosen != "local" and not avail.get(chosen):
        raise ImportError(f"backend '{chosen}' is not installed")
    n_workers = cores if workers == "auto" else int(workers)
    if chosen == "local" and not in_memory:
        n_workers = max(1, min(n_workers, cores))
    # partitions: big enough to amortize scheduling, small enough that decoded partitions fit concurrently
    per_worker = ram / max(1, n_workers)
    part = int(min(max(32 * 1024 ** 2, per_worker / (expansion * 2.5)), 512 * 1024 ** 2))
    if mod in ("image", "audio", "video"):
        part = int(min(part, 256 * 1024 ** 2))
    if total and total / part > 50_000:
        part = int(total / 50_000)
        reasons.append("partitions enlarged to keep the task count manageable for the scheduler")
    if total and part > total:
        part = max(1, int(total / max(1, n_workers)))
    reasons.append(f"partitions of ~{format_size(part)} ({max(1, int(total / part)) if total else 1} tasks) so "
                   f"{n_workers} concurrent decoded partitions stay within the budget")
    batch_rows = 65_536 if mod == "tabular" else (64 if use_gpu else 16)
    gb = total / 1e9
    rate = BASE_GB_PER_CORE_HOUR / cost_factor * (8 if use_gpu else 1)
    eff = 0.85 if chosen == "local" else (0.7 if shuffle else 0.8)
    hours = gb / (rate * max(1, n_workers) * eff) if gb else 0.0
    cost = round(hours * n_workers * cost_per_core_hour, 2) if cost_per_core_hour else None
    if use_gpu:
        reasons.append(f"{len(gpus)} GPU(s) available for {operation}")
    if deadline_hours and hours > deadline_hours:
        needed = int(n_workers * hours / deadline_hours) + 1
        reasons.append(f"estimated {hours:.1f} h exceeds the {deadline_hours} h deadline: about {needed} workers would be needed")
    if shuffle and chosen == "local" and not in_memory:
        reasons.append(f"{operation} on larger-than-memory data runs out-of-core (DuckDB / Polars streaming spill to disk)")
    return ExecutionPlan(chosen, n_workers, part, batch_rows, in_memory, use_gpu, working, round(hours, 4), cost, reasons)
