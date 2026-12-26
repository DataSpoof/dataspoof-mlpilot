"""GPUs on the Hub's machine and on its workers: what they are, how busy they are, who uses them.

``detect()`` asks ``nvidia-smi`` (no Python package needed) for each GPU's name, memory, utilisation,
temperature and power, and the processes on it; without ``nvidia-smi`` it falls back to PyTorch (memory
only). Workers report the same through their heartbeat.

``idle_findings`` turns a utilisation history into plain findings ("GPU 0 has been under 5% busy for 6
hours"), and ``workspace_gpu_use`` / ``check_gpu_quota`` share GPUs between workspaces: a workspace's policy
may set ``gpu_quota`` (GPUs its running and queued jobs may hold at once).
"""

from __future__ import annotations

import shutil
import subprocess
import sys

IDLE_PCT = 5.0          # under this utilisation a GPU counts as idle
BUSY_PCT = 90.0


def _num(v):
    try:
        return float(v)
    except (TypeError, ValueError):
        return None


def _smi(args: list[str]) -> list[list[str]]:
    res = subprocess.run(["nvidia-smi", *args, "--format=csv,noheader,nounits"], capture_output=True, text=True,
                         timeout=10, check=True)
    return [[p.strip() for p in line.split(",")] for line in res.stdout.strip().splitlines() if line.strip()]


def detect() -> list[dict]:
    """``[{"index", "name", "uuid", "memory_total_mb", "memory_used_mb", "utilization_pct", "memory_pct",
    "temperature_c", "power_w", "processes": [{"pid", "name", "memory_mb"}], "source"}]``; [] without GPUs."""
    if shutil.which("nvidia-smi"):
        try:
            rows = _smi(["--query-gpu=index,name,uuid,memory.total,memory.used,utilization.gpu,temperature.gpu,power.draw"])
            procs: dict = {}
            try:
                for uuid, pid, pname, mem in _smi(["--query-compute-apps=gpu_uuid,pid,process_name,used_memory"]):
                    procs.setdefault(uuid, []).append({"pid": int(pid), "name": pname.rsplit("/", 1)[-1].rsplit("\\", 1)[-1],
                                                       "memory_mb": _num(mem)})
            except Exception:  # noqa: BLE001 - process listing isn't allowed everywhere
                pass
            out = []
            for idx, name, uuid, tot, used, util, temp, power in rows:
                tot_f, used_f = _num(tot) or 0.0, _num(used) or 0.0
                out.append({"index": int(idx), "name": name, "uuid": uuid, "memory_total_mb": tot_f,
                            "memory_used_mb": used_f, "utilization_pct": _num(util),
                            "memory_pct": round(100 * used_f / tot_f, 1) if tot_f else None,
                            "temperature_c": _num(temp), "power_w": _num(power), "processes": procs.get(uuid, []),
                            "source": "nvidia-smi"})
            return out
        except Exception:  # noqa: BLE001 - fall through to torch
            pass
    if "torch" in sys.modules:               # importing torch only to look costs ~150 MB: use it if it's already loaded
        try:
            import torch
            if torch.cuda.is_available():
                out = []
                for i in range(torch.cuda.device_count()):
                    free, total = torch.cuda.mem_get_info(i)
                    used = total - free
                    out.append({"index": i, "name": torch.cuda.get_device_name(i), "uuid": None,
                                "memory_total_mb": round(total / 2 ** 20), "memory_used_mb": round(used / 2 ** 20),
                                "utilization_pct": None, "memory_pct": round(100 * used / total, 1) if total else None,
                                "temperature_c": None, "power_w": None, "processes": [], "source": "torch"})
                return out
        except Exception:  # noqa: BLE001
            pass
    return []


def summary(gpus: list[dict]) -> dict:
    util = [g["utilization_pct"] for g in gpus if g.get("utilization_pct") is not None]
    return {"count": len(gpus),
            "memory_total_mb": round(sum(g.get("memory_total_mb") or 0 for g in gpus)),
            "memory_used_mb": round(sum(g.get("memory_used_mb") or 0 for g in gpus)),
            "utilization_pct": round(sum(util) / len(util), 1) if util else None,
            "idle": sum(1 for u in util if u < IDLE_PCT), "busy": sum(1 for u in util if u >= BUSY_PCT)}


def idle_findings(history: dict, *, hourly_cost: float | None = None, min_samples: int = 6) -> list[dict]:
    """``history``: ``{gpu label: [utilisation %, ...]}`` oldest first, one sample per check (about a minute
    apart when the Console is open, every scheduler tick otherwise). Finds GPUs that sat idle or were pinned
    at full use for the whole window."""
    out = []
    for label, vals in history.items():
        vals = [v for v in vals if v is not None]
        if len(vals) < min_samples:
            continue
        mean = sum(vals) / len(vals)
        if max(vals) < IDLE_PCT:
            msg = f"{label} stayed under {IDLE_PCT:.0f}% busy in all {len(vals)} recent checks"
            if hourly_cost:
                msg += f" (about {hourly_cost:,.0f} an hour paid for nothing)"
            out.append({"gpu": label, "kind": "idle", "mean_pct": round(mean, 1), "message": msg,
                        "advice": "Schedule training or batch scoring on it, share it with another workspace, or "
                                  "switch it off when nothing is queued."})
        elif min(vals) >= BUSY_PCT:
            out.append({"gpu": label, "kind": "saturated", "mean_pct": round(mean, 1),
                        "message": f"{label} stayed over {BUSY_PCT:.0f}% busy in all {len(vals)} recent checks",
                        "advice": "Jobs are probably waiting for it: add a GPU worker, use mixed precision, or set "
                                  "workspace GPU quotas so one team can't hold it all."})
    return out


def job_gpus(job) -> int:
    """GPUs a compute job holds: its spec's ``resources.gpus`` x ``nodes`` unless it runs on the CPU."""
    spec = ((job.config or {}).get("spec") or {})
    res = spec.get("resources") or {}
    if str(res.get("device", "auto")).lower() == "cpu":
        return 0
    try:
        return max(0, int(res.get("gpus", 0) or 0)) * max(1, int(res.get("nodes", 1) or 1))
    except (TypeError, ValueError):
        return 0


def workspace_gpu_use(session, workspace_id: str) -> int:
    from sqlalchemy import select

    from .db import ComputeCluster, ComputeJob
    used = 0
    for j in session.scalars(select(ComputeJob).where(ComputeJob.workspace_id == workspace_id,
                                                      ComputeJob.status.in_(("running", "queued", "paused")))):
        cl = session.get(ComputeCluster, j.cluster_id) if j.cluster_id else None
        if cl is not None and cl.gpus:
            used += min(job_gpus(j), cl.gpus)
    return used


def check_gpu_quota(session, ws, requested: int) -> None:
    """Refuse a job that would take the workspace past its ``gpu_quota`` (no quota: no limit)."""
    quota = (ws.policy or {}).get("gpu_quota")
    if quota is None or requested <= 0:
        return
    used = workspace_gpu_use(session, ws.id)
    if used + requested > int(quota):
        from .security import AuthError
        raise AuthError(429, f"This job needs {requested} GPU(s), and workspace {ws.name} already holds {used} of its "
                             f"quota of {quota}. Wait for a running job to finish, ask an admin to raise the quota, or run "
                             "it on the CPU (resources.device = 'cpu').")
