"""Accelerators: list them, pick one, and watch memory while training."""

from __future__ import annotations

import os


def _torch():
    try:
        import torch
        return torch
    except ImportError:
        return None


def list_devices() -> list[dict]:
    """Every device training can use: CUDA GPUs (with free / total memory), Apple MPS, and the CPU."""
    torch = _torch()
    out: list[dict] = []
    if torch is not None and torch.cuda.is_available():
        for i in range(torch.cuda.device_count()):
            try:
                free, total = torch.cuda.mem_get_info(i)
            except Exception:  # noqa: BLE001 - an old driver
                free, total = 0, torch.cuda.get_device_properties(i).total_memory
            p = torch.cuda.get_device_properties(i)
            out.append({"device": f"cuda:{i}", "kind": "cuda", "name": p.name, "total_gb": round(total / 1024 ** 3, 2),
                        "free_gb": round(free / 1024 ** 3, 2), "capability": f"{p.major}.{p.minor}",
                        "bf16": bool(getattr(torch.cuda, "is_bf16_supported", lambda: False)())})
    if torch is not None and getattr(torch.backends, "mps", None) is not None and torch.backends.mps.is_available():
        out.append({"device": "mps", "kind": "mps", "name": "Apple GPU (MPS)", "total_gb": None, "free_gb": None})
    try:
        import psutil
        vm = psutil.virtual_memory()
        cpu = {"total_gb": round(vm.total / 1024 ** 3, 2), "free_gb": round(vm.available / 1024 ** 3, 2)}
    except ImportError:
        cpu = {"total_gb": None, "free_gb": None}
    out.append({"device": "cpu", "kind": "cpu", "name": f"CPU ({os.cpu_count() or 1} threads)", **cpu})
    return out


def select_device(preference: str = "auto", *, min_free_gb: float | None = None) -> str:
    """``auto``: the CUDA GPU with the most free memory (at least ``min_free_gb``), else MPS, else CPU.
    Under ``torchrun`` each process takes the GPU of its ``LOCAL_RANK``."""
    torch = _torch()
    if preference not in ("auto", "gpu", "cuda"):
        if preference.startswith("cuda") and (torch is None or not torch.cuda.is_available()):
            raise RuntimeError(f"{preference} was requested but CUDA isn't available")
        return preference
    if torch is not None and torch.cuda.is_available():
        if "LOCAL_RANK" in os.environ:
            return f"cuda:{int(os.environ['LOCAL_RANK'])}"
        gpus = [d for d in list_devices() if d["kind"] == "cuda"]
        ok = [d for d in gpus if min_free_gb is None or (d["free_gb"] or 0) >= min_free_gb]
        if ok:
            return max(ok, key=lambda d: d["free_gb"] or 0)["device"]
        if preference in ("gpu", "cuda"):
            raise RuntimeError(f"No GPU has {min_free_gb} GB free")
    elif preference in ("gpu", "cuda"):
        raise RuntimeError("A GPU was requested but none is available")
    if torch is not None and getattr(torch.backends, "mps", None) is not None and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


class MemoryMonitor:
    """Peak accelerator memory and process RSS between ``reset()`` calls (one epoch)."""

    def __init__(self, device: str):
        self.device = device
        self.torch = _torch()
        try:
            import psutil
            self.proc = psutil.Process()
        except ImportError:
            self.proc = None
        self.peak_rss = 0

    def reset(self):
        if self.torch is not None and self.device.startswith("cuda"):
            self.torch.cuda.reset_peak_memory_stats(self.device)
        self.peak_rss = self.rss()

    def rss(self) -> int:
        return self.proc.memory_info().rss if self.proc is not None else 0

    def sample(self):
        self.peak_rss = max(self.peak_rss, self.rss())

    def read(self) -> dict:
        self.sample()
        out = {"rss_gb": round(self.peak_rss / 1024 ** 3, 3)}
        if self.torch is not None and self.device.startswith("cuda"):
            out["gpu_mem_gb"] = round(self.torch.cuda.max_memory_allocated(self.device) / 1024 ** 3, 3)
            free, total = self.torch.cuda.mem_get_info(self.device)
            out["gpu_free_gb"] = round(free / 1024 ** 3, 3)
        return out
