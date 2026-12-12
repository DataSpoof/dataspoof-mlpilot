"""Resource profile and budgets: what this machine has, what a workflow may use, and the governor that holds
it to that.

* :func:`resource_profile` - RAM (total / available / this process), CPU cores, SSD free space and measured
  sequential write / read speed at the spill directory, GPUs.
* :class:`Budget` - ``max_memory`` (whole process, RSS), ``max_disk`` (spill), ``workers``, ``accelerator``;
  the *working* memory is what is left after the process's own baseline (Python, libraries).
* :class:`MemoryGovernor` - a background sampler of the process tree's RSS: records the peak, raises a
  *pressure* flag at 85 % of the budget (the engine halves its batch size) and an *exceeded* flag above it
  (the engine checkpoints and stops with :class:`MemoryBudgetExceeded` instead of letting the OS kill it).
* :class:`IOMeter` - bytes read and written by the process tree and the peak size of the spill directory.
"""

from __future__ import annotations

import dataclasses
import os
import shutil
import tempfile
import threading
import time
from pathlib import Path
from typing import Any

from ..bigdata.memory import MemoryBudgetExceeded, format_size, parse_size

__all__ = [
    "Budget",
    "DiskBudgetExceeded",
    "IOMeter",
    "MemoryBudgetExceeded",
    "MemoryGovernor",
    "ResourceProfile",
    "dir_size",
    "format_size",
    "parse_size",
    "resource_profile",
    "tree_rss",
]


class DiskBudgetExceeded(RuntimeError):
    """Spill files grew past ``max_disk``."""


def _proc():
    import psutil
    return psutil.Process()


def tree_rss(proc=None) -> int:
    """Resident memory of a process and all its children (worker processes count against the budget)."""
    try:
        import psutil
        p = proc or psutil.Process()
        total = p.memory_info().rss
        for c in p.children(recursive=True):
            try:
                total += c.memory_info().rss
            except psutil.Error:
                pass
        return int(total)
    except Exception:  # noqa: BLE001 - psutil missing or the process went away
        return 0


def dir_size(path) -> int:
    total = 0
    for root, _, files in os.walk(path):
        for f in files:
            try:
                total += os.path.getsize(os.path.join(root, f))
            except OSError:
                pass
    return total


def _disk_speed(spill_dir: Path, probe_bytes: int = 64 * 1024 ** 2) -> tuple:
    """Sequential write and read throughput (bytes/s) of the spill device, measured with a 64 MB probe file.
    The read figure can include the OS page cache; the write figure is fsync'ed."""
    spill_dir.mkdir(parents=True, exist_ok=True)
    f = spill_dir / f".mlpilot-probe-{os.getpid()}"
    block = os.urandom(1024 * 1024)
    try:
        t = time.perf_counter()
        with open(f, "wb") as fh:
            fh.writelines(block for _ in range(probe_bytes // len(block)))
            fh.flush()
            os.fsync(fh.fileno())
        w = probe_bytes / max(1e-6, time.perf_counter() - t)
        t = time.perf_counter()
        with open(f, "rb") as fh:
            while fh.read(8 * 1024 * 1024):
                pass
        r = probe_bytes / max(1e-6, time.perf_counter() - t)
        return w, r
    except OSError:
        return None, None
    finally:
        try:
            f.unlink()
        except OSError:
            pass


@dataclasses.dataclass
class ResourceProfile:
    cpus: int
    physical_cpus: int | None
    total_ram: int | None
    available_ram: int | None
    process_rss: int
    spill_dir: str
    disk_free: int
    disk_write_bps: float | None
    disk_read_bps: float | None
    gpus: list
    cpu_model: str | None = None
    os: str | None = None

    @property
    def has_gpu(self) -> bool:
        return bool(self.gpus)

    def to_dict(self) -> dict:
        return dataclasses.asdict(self)

    def summary(self) -> str:
        gpu = ", ".join(f"{g['name']} ({format_size(g['total'])})" for g in self.gpus) or "none"
        disk = (f", write {format_size(self.disk_write_bps)}/s, read {format_size(self.disk_read_bps or 0)}/s"
                if self.disk_write_bps else "")
        return (f"CPU {self.cpus} logical cores ({self.physical_cpus or '?'} physical){' - ' + self.cpu_model if self.cpu_model else ''}\n"
                f"RAM {format_size(self.total_ram or 0)} total, {format_size(self.available_ram or 0)} available, "
                f"this process {format_size(self.process_rss)}\n"
                f"SSD {format_size(self.disk_free)} free at {self.spill_dir}{disk}\n"
                f"GPU {gpu}")


def resource_profile(spill_dir=None, *, measure_disk: bool = True, gpus: bool = True) -> ResourceProfile:
    """Measure this machine now. ``measure_disk`` writes and reads a 64 MB probe in ``spill_dir``."""
    import platform

    from ..bigdata.memory import _gpus
    spill = Path(spill_dir or Path(tempfile.gettempdir()) / "mlpilot-spill")
    spill.mkdir(parents=True, exist_ok=True)
    try:
        import psutil
        vm = psutil.virtual_memory()
        total, avail, phys = int(vm.total), int(vm.available), psutil.cpu_count(logical=False)
    except ImportError:          # pragma: no cover
        total = avail = phys = None  # type: ignore[assignment]
    w, r = _disk_speed(spill) if measure_disk else (None, None)
    return ResourceProfile(cpus=os.cpu_count() or 1, physical_cpus=phys, total_ram=total, available_ram=avail,
                           process_rss=tree_rss(), spill_dir=str(spill), disk_free=int(shutil.disk_usage(spill).free),
                           disk_write_bps=w, disk_read_bps=r, gpus=_gpus() if gpus else [],
                           cpu_model=platform.processor() or None, os=f"{platform.system()} {platform.release()}")


@dataclasses.dataclass
class Budget:
    """What a workflow may use. ``max_memory`` caps the whole process tree's RSS (default: 70 % of available
    RAM); ``max_disk`` caps spill files (default: 50 % of free space); ``workers`` CPU processes / threads."""

    max_memory: Any = None
    max_disk: Any = None
    workers: Any = "auto"
    accelerator: str = "cpu"           # cpu | gpu | auto
    spill_dir: Any = None

    def resolve(self, res: ResourceProfile) -> Budget:
        avail = res.available_ram or 4 * 1024 ** 3
        self.memory_bytes = parse_size(self.max_memory) or int(avail * 0.7)
        self.disk_bytes = parse_size(self.max_disk) or int(res.disk_free * 0.5)
        w = self.workers
        self.worker_count = max(1, min(res.cpus, 8) if w in (None, "auto") else int(w))
        if self.accelerator not in ("cpu", "gpu", "auto"):
            raise ValueError("accelerator must be 'cpu', 'gpu' or 'auto'")
        self.use_gpu = self.accelerator == "gpu" or (self.accelerator == "auto" and res.has_gpu)
        self.baseline_rss = res.process_rss
        self.working_bytes = max(32 * 1024 ** 2, self.memory_bytes - self.baseline_rss)
        self.spill_path = Path(self.spill_dir or res.spill_dir)
        return self

    def warnings(self, res: ResourceProfile) -> list:
        out = []
        if res.available_ram and self.memory_bytes > res.available_ram:
            out.append(f"max_memory {format_size(self.memory_bytes)} is more than the {format_size(res.available_ram)} "
                       "available now: the OS may swap")
        if self.memory_bytes <= self.baseline_rss:
            out.append(f"max_memory {format_size(self.memory_bytes)} is below this process's own footprint "
                       f"({format_size(self.baseline_rss)}); the engine plans with a 32 MB working set")
        if self.disk_bytes > res.disk_free:
            out.append(f"max_disk {format_size(self.disk_bytes)} is more than the {format_size(res.disk_free)} free")
        if self.accelerator == "gpu" and not res.has_gpu:
            out.append("accelerator='gpu' but no GPU was found: GPU stages will run on CPU")
        return out

    def to_dict(self) -> dict:
        return {"max_memory": format_size(self.memory_bytes), "working_memory": format_size(self.working_bytes),
                "max_disk": format_size(self.disk_bytes), "workers": self.worker_count, "accelerator": self.accelerator,
                "gpu": self.use_gpu, "spill_dir": str(self.spill_path)}


class MemoryGovernor:
    """Samples RSS of the process tree every ``interval`` seconds while a workflow runs."""

    def __init__(self, limit_bytes: int, *, soft: float = 0.85, interval: float = 0.05):
        self.limit, self.soft_limit, self.interval = int(limit_bytes), int(limit_bytes * soft), interval
        self.start_rss = tree_rss()
        self.peak = self.start_rss
        self.pressure_events = 0
        self.exceeded = False
        self._pressure = threading.Event()
        self._above = False
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None

    def _run(self):
        while not self._stop.is_set():
            r = tree_rss()
            self.peak = max(self.peak, r)
            if r > self.limit:
                self.exceeded = True
            # edge-triggered: one event per episode above the soft limit, re-armed once memory falls back
            # below 95 % of it (a level trigger would shrink the batches on every sample)
            if r > self.soft_limit and not self._above:
                self._above = True
                self.pressure_events += 1
                self._pressure.set()
            elif r < self.soft_limit * 0.95:
                self._above = False
            self._stop.wait(self.interval)

    def __enter__(self):
        self._thread = threading.Thread(target=self._run, daemon=True, name="mlpilot-memory-governor")
        self._thread.start()
        return self

    def __exit__(self, *exc):
        self._stop.set()
        if self._thread:
            self._thread.join(timeout=1)
        self.peak = max(self.peak, tree_rss())

    def take_pressure(self) -> bool:
        """True once per pressure episode (the caller shrinks its batches, then the flag re-arms)."""
        if self._pressure.is_set():
            self._pressure.clear()
            return True
        return False

    def check(self, where: str = ""):
        if self.exceeded:
            raise MemoryBudgetExceeded(f"process memory went over {format_size(self.limit)} {where}".strip())

    @property
    def working_peak(self) -> int:
        return max(0, self.peak - self.start_rss)


class IOMeter:
    """Disk bytes read / written by this process tree between ``start`` and ``stop``, and the spill peak."""

    def __init__(self, spill_dir=None, max_disk: int | None = None):
        self.spill_dir, self.max_disk = (Path(spill_dir) if spill_dir else None), max_disk
        self.read_bytes = self.write_bytes = 0
        self.spill_peak = 0
        self._r0 = self._w0 = 0

    @staticmethod
    def _counters():
        try:
            import psutil
            p = psutil.Process()
            r = w = 0
            for proc in [p, *p.children(recursive=True)]:
                try:
                    io = proc.io_counters()
                    r += io.read_bytes
                    w += io.write_bytes
                except (psutil.Error, AttributeError):
                    pass
            return r, w
        except Exception:  # noqa: BLE001
            return 0, 0

    def start(self) -> IOMeter:
        self._r0, self._w0 = self._counters()
        return self

    def sample_spill(self) -> int:
        if self.spill_dir and self.spill_dir.exists():
            s = dir_size(self.spill_dir)
            self.spill_peak = max(self.spill_peak, s)
            if self.max_disk and s > self.max_disk:
                raise DiskBudgetExceeded(f"spill files reached {format_size(s)}, over max_disk {format_size(self.max_disk)}")
            return s
        return 0

    def stop(self) -> IOMeter:
        r, w = self._counters()
        self.read_bytes, self.write_bytes = max(0, r - self._r0), max(0, w - self._w0)
        self.sample_spill()
        return self
