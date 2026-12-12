"""Memory Intelligence Engine: never load more than fits.

* ``resources()`` - RAM (total / available / this process), CPU cores and load, GPUs and VRAM.
* ``parse_size("8GB")`` / ``format_size``.
* ``MemoryBudget`` - budgets at three levels: dataset (working set), worker (RAM per worker) and task
  (max memory and time per task); ``can_run(task_bytes)`` and ``concurrency_for(task_bytes)``.
* ``AdaptiveBatcher`` - batch sizes that follow measured memory: starts from an estimate, grows
  while batches are cheap, halves on memory pressure or ``MemoryError`` (out-of-memory protection
  by retrying smaller instead of crashing).
* ``SpillStore`` - intermediate Arrow tables spilled to disk and read back memory-mapped (zero-copy).
* ``BoundedQueue`` - backpressure between producers (readers) and consumers (workers).
* ``memory_guard`` - a context manager that measures peak RSS of a block and raises
  ``MemoryBudgetExceeded`` when a task goes over its budget.
"""

from __future__ import annotations

import contextlib
import dataclasses
import os
import queue
import re
import shutil
import tempfile
import threading
import time
import uuid
from pathlib import Path
from typing import Any

_UNITS = {"b": 1, "kb": 1e3, "mb": 1e6, "gb": 1e9, "tb": 1e12, "kib": 1024, "mib": 1024 ** 2, "gib": 1024 ** 3,
          "tib": 1024 ** 4, "k": 1e3, "m": 1e6, "g": 1e9, "t": 1e12}


class MemoryBudgetExceeded(MemoryError):
    """A task used more memory than its budget allows."""


def parse_size(value) -> int:
    """``"8GB"`` / ``"512 MiB"`` / ``1e9`` / ``None`` -> bytes (None -> 0)."""
    if value is None:
        return 0
    if isinstance(value, (int, float)):
        return int(value)
    m = re.fullmatch(r"\s*([\d.]+)\s*([a-zA-Z]*)\s*", str(value))
    if not m:
        raise ValueError(f"can't parse size {value!r} (use e.g. '8GB', '512MiB')")
    unit = (m.group(2) or "b").lower()
    if unit not in _UNITS:
        raise ValueError(f"unknown size unit in {value!r}")
    return int(float(m.group(1)) * _UNITS[unit])


def format_size(n: float) -> str:
    for unit in ("B", "KB", "MB", "GB", "TB"):
        if abs(n) < 1000 or unit == "TB":
            return f"{n:.1f} {unit}" if unit != "B" else f"{int(n)} B"
        n /= 1000
    return f"{n:.1f} TB"


def _gpus() -> list:
    import sys
    try:
        if "torch" not in sys.modules and shutil.which("nvidia-smi"):
            raise ImportError("prefer nvidia-smi: importing torch costs ~150 MB of RAM")
        import torch
        if torch.cuda.is_available():
            out = []
            for i in range(torch.cuda.device_count()):
                free, total = torch.cuda.mem_get_info(i)
                out.append({"index": i, "name": torch.cuda.get_device_name(i), "total": int(total), "free": int(free)})
            return out
    except Exception:      # noqa: BLE001 - no torch / no CUDA
        pass
    if shutil.which("nvidia-smi"):
        import subprocess
        try:
            res = subprocess.run(["nvidia-smi", "--query-gpu=index,name,memory.total,memory.free", "--format=csv,noheader,nounits"],
                                 capture_output=True, text=True, timeout=10, check=True)
            out = []
            for line in res.stdout.strip().splitlines():
                idx, name, tot_mb, free_mb = [p.strip() for p in line.split(",")]
                out.append({"index": int(idx), "name": name, "total": int(tot_mb) * 1024 ** 2, "free": int(free_mb) * 1024 ** 2})
            return out
        except Exception:  # noqa: BLE001
            return []
    return []


def resources(*, gpus: bool = True) -> dict:
    """What this machine has right now."""
    out: dict = {"cpus": os.cpu_count() or 1}
    try:
        import psutil
        vm = psutil.virtual_memory()
        out.update(total_ram=int(vm.total), available_ram=int(vm.available), ram_percent=float(vm.percent),
                   process_rss=int(psutil.Process().memory_info().rss), cpu_percent=float(psutil.cpu_percent(interval=None)),
                   disk_free=int(shutil.disk_usage(tempfile.gettempdir()).free))
    except ImportError:
        out.update(total_ram=None, available_ram=None, process_rss=None, disk_free=int(shutil.disk_usage(tempfile.gettempdir()).free))
    out["gpus"] = _gpus() if gpus else []
    return out


def rss() -> int:
    try:
        import psutil
        return int(psutil.Process().memory_info().rss)
    except ImportError:
        return 0


@dataclasses.dataclass
class MemoryBudget:
    """Resource budgets. ``worker_memory``: RAM one worker may use (default: 70 % of what's available
    divided by ``workers``); ``task_memory``: max for one task (default: worker_memory / 2, leaving room
    for the task's input and output to coexist); ``dataset_working_set``: the largest intermediate
    result allowed in memory before spilling to disk."""

    memory_limit: Any = None
    workers: int | None = None
    task_memory: Any = None
    task_timeout: float | None = None
    dataset_working_set: Any = None
    safety: float = 0.7

    def __post_init__(self):
        res = resources(gpus=False)
        avail = res.get("available_ram") or 4 * 1024 ** 3
        self.limit_bytes = parse_size(self.memory_limit) or int(avail * self.safety)
        self.workers = self.workers or max(1, min(res["cpus"], 8))
        self.worker_bytes = max(64 * 1024 ** 2, self.limit_bytes // self.workers)
        self.task_bytes = parse_size(self.task_memory) or self.worker_bytes // 2
        self.working_set_bytes = parse_size(self.dataset_working_set) or self.limit_bytes // 2

    def concurrency_for(self, task_bytes: int) -> int:
        """How many tasks of this size can run side by side within the limit."""
        return max(1, min(self.workers or 1, self.limit_bytes // max(1, task_bytes)))

    def can_run(self, task_bytes: int) -> bool:
        return task_bytes <= self.task_bytes

    def summary(self) -> str:
        return (f"memory limit {format_size(self.limit_bytes)}, {self.workers} workers x {format_size(self.worker_bytes)}, "
                f"task <= {format_size(self.task_bytes)}, working set <= {format_size(self.working_set_bytes)}")


class AdaptiveBatcher:
    """Batch size (rows / items) that adapts to measured memory per item.

    >>> b = AdaptiveBatcher(target_bytes=256 * 2**20, initial=10_000)
    >>> n = b.size; ...process n rows using X bytes...; b.observe(n, X)
    >>> b.shrink()       # after a MemoryError: halve and retry
    """

    def __init__(self, *, target_bytes: int, initial: int = 10_000, minimum: int = 1, maximum: int = 5_000_000,
                 growth: float = 1.5):
        self.target, self.size, self.minimum, self.maximum, self.growth = target_bytes, initial, minimum, maximum, growth
        self.bytes_per_item: float | None = None
        self.history: list = []

    def observe(self, items: int, bytes_used: int):
        if items <= 0:
            return
        bpi = max(1.0, bytes_used / items)
        self.bytes_per_item = bpi if self.bytes_per_item is None else 0.7 * self.bytes_per_item + 0.3 * bpi
        ideal = int(self.target / self.bytes_per_item)
        self.size = int(max(self.minimum, min(self.maximum, ideal, int(self.size * self.growth) if ideal > self.size else ideal)))
        self.history.append((items, bytes_used, self.size))

    def shrink(self, factor: float = 0.5) -> int:
        self.size = max(self.minimum, int(self.size * factor))
        self.history.append((0, -1, self.size))
        return self.size


def estimate_row_bytes(frame) -> float:
    """Average in-memory bytes per row of a Polars / Arrow table."""
    try:
        n = frame.height if hasattr(frame, "height") else frame.num_rows
        size = frame.estimated_size() if hasattr(frame, "estimated_size") else frame.nbytes
        return size / max(1, n)
    except Exception:      # noqa: BLE001
        return 100.0


class SpillStore:
    """Spill Arrow tables / Polars frames to disk (Arrow IPC) and read them back memory-mapped."""

    def __init__(self, directory=None):
        self.dir = Path(directory or tempfile.mkdtemp(prefix="mlpilot-spill-"))
        self.dir.mkdir(parents=True, exist_ok=True)
        self.bytes_spilled = 0
        self.keys: list = []

    def put(self, table, key: str | None = None) -> str:
        import pyarrow as pa
        import pyarrow.ipc as ipc
        key = key or uuid.uuid4().hex
        t = table.to_arrow() if hasattr(table, "to_arrow") else table
        path = self.dir / f"{key}.arrow"
        with pa.OSFile(str(path), "wb") as sink, ipc.new_file(sink, t.schema) as writer:
            writer.write_table(t)
        self.bytes_spilled += path.stat().st_size
        self.keys.append(key)
        return key

    def get(self, key: str, *, as_polars: bool = True):
        """Memory-mapped read: the OS pages data in on demand, nothing is copied up front."""
        import pyarrow as pa
        import pyarrow.ipc as ipc
        source = pa.memory_map(str(self.dir / f"{key}.arrow"), "r")
        t = ipc.open_file(source).read_all()
        if as_polars:
            import polars as pl
            return pl.from_arrow(t)
        return t

    def concat(self, *, as_polars: bool = True):
        import pyarrow as pa
        t = pa.concat_tables([self.get(k, as_polars=False) for k in self.keys]) if self.keys else None
        if t is None:
            return None
        if as_polars:
            import polars as pl
            return pl.from_arrow(t)
        return t

    def clear(self):
        shutil.rmtree(self.dir, ignore_errors=True)
        self.keys = []

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.clear()


class BoundedQueue:
    """A queue with a byte and item limit: ``put`` blocks while consumers are behind (backpressure)."""

    def __init__(self, *, max_items: int = 8, max_bytes: int | None = None):
        self._q: queue.Queue = queue.Queue(maxsize=max_items)
        self.max_bytes = max_bytes
        self._bytes = 0
        self._cv = threading.Condition()
        self.waits = 0

    def put(self, item, nbytes: int = 0, timeout: float | None = None):
        with self._cv:
            while self.max_bytes and self._bytes + nbytes > self.max_bytes and self._bytes > 0:
                self.waits += 1
                if not self._cv.wait(timeout=timeout or 60):
                    raise TimeoutError("consumer is not keeping up (backpressure timeout)")
            self._bytes += nbytes
        if self._q.full():
            self.waits += 1
        self._q.put((item, nbytes), timeout=timeout)

    def get(self, timeout: float | None = None):
        item, nbytes = self._q.get(timeout=timeout)
        with self._cv:
            self._bytes -= nbytes
            self._cv.notify_all()
        return item

    def qsize(self) -> int:
        return self._q.qsize()


@contextlib.contextmanager
def memory_guard(limit_bytes: int | None = None, *, interval: float = 0.05):
    """Measure the peak RSS growth of a block (``guard.peak``); with ``limit_bytes``, raise
    ``MemoryBudgetExceeded`` when the block's growth went over the limit."""
    class Guard:
        peak = 0
        start = rss()
    g = Guard()
    stop = threading.Event()

    def watch():
        while not stop.is_set():
            g.peak = max(g.peak, rss() - g.start)
            time.sleep(interval)
    t = threading.Thread(target=watch, daemon=True)
    t.start()
    try:
        yield g
    finally:
        stop.set()
        t.join(timeout=1)
        g.peak = max(g.peak, rss() - g.start)
    if limit_bytes and g.peak > limit_bytes:
        raise MemoryBudgetExceeded(f"task used {format_size(g.peak)} > budget {format_size(limit_bytes)}")
