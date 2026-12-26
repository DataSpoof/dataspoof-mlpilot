"""Benchmarks you can compare: catch a release, a new model version or a config change that makes things slower.

>>> res = [run_benchmark("score-1", lambda: score(one_record)), run_benchmark("score-1000", lambda: score(batch))]
>>> save(res, "bench/current.json")
>>> report = compare(load("bench/baseline.json"), load("bench/current.json"), tolerance=0.10)
>>> report["ok"], report["regressions"]

``compare`` flags a benchmark as a regression when its median got slower by more than ``tolerance`` *and* by
more than ``noise_floor_ms`` (timer noise on tiny numbers isn't a regression), and when the run-to-run spread
doesn't explain it. ``mlpilot bench compare baseline.json current.json`` does the same on the command line and
exits with 1 on a regression, for CI.
"""

from __future__ import annotations

import datetime as _dt
import json
import os
import platform
import statistics
import time
from pathlib import Path


def _env() -> dict:
    return {"python": platform.python_version(), "machine": platform.machine(), "system": platform.system(),
            "cpus": os.cpu_count()}


def run_benchmark(name: str, fn, *, repeats: int = 15, warmup: int = 2) -> dict:
    for _ in range(max(0, warmup)):
        fn()
    times = []
    for _ in range(max(1, repeats)):
        t = time.perf_counter()
        fn()
        times.append((time.perf_counter() - t) * 1000)
    times.sort()
    return {"name": name, "runs": len(times), "p50_ms": round(statistics.median(times), 4),
            "p95_ms": round(times[min(len(times) - 1, int(0.95 * (len(times) - 1)))], 4),
            "mean_ms": round(statistics.fmean(times), 4),
            "stdev_ms": round(statistics.stdev(times), 4) if len(times) > 1 else 0.0,
            "at": _dt.datetime.now(_dt.timezone.utc).isoformat(timespec="seconds"), "env": _env()}


def save(results: list[dict], path) -> Path:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps({"benchmarks": results}, indent=2), encoding="utf-8")
    return p


def load(path) -> list[dict]:
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    return data["benchmarks"] if isinstance(data, dict) else data


def compare(baseline: list[dict], current: list[dict], *, tolerance: float = 0.10, noise_floor_ms: float = 0.5) -> dict:
    base = {b["name"]: b for b in baseline}
    out = {"regressions": [], "improvements": [], "unchanged": [], "new": [], "missing": [], "tolerance": tolerance}
    for cur in current:
        b = base.get(cur["name"])
        if b is None:
            out["new"].append(cur["name"])
            continue
        old, new = float(b["p50_ms"]), float(cur["p50_ms"])
        change = (new - old) / old if old > 0 else 0.0
        spread = max(float(b.get("stdev_ms") or 0), float(cur.get("stdev_ms") or 0))
        row = {"name": cur["name"], "baseline_ms": old, "current_ms": new, "change": round(change, 4)}
        if change > tolerance and new - old > max(noise_floor_ms, 2 * spread):
            out["regressions"].append(row)
        elif change < -tolerance and old - new > max(noise_floor_ms, 2 * spread):
            out["improvements"].append(row)
        else:
            out["unchanged"].append(row)
    names = {c["name"] for c in current}
    out["missing"] = [n for n in base if n not in names]
    out["ok"] = not out["regressions"]
    return out


def format_report(rep: dict) -> str:
    lines = []
    for kind, label in (("regressions", "SLOWER"), ("improvements", "faster"), ("unchanged", "same")):
        for r in rep[kind]:
            lines.append(f"{label:<7} {r['name']:<30} {r['baseline_ms']:>10.3f} -> {r['current_ms']:>10.3f} ms "
                         f"({r['change']:+.1%})")
    for n in rep["new"]:
        lines.append(f"new     {n}")
    for n in rep["missing"]:
        lines.append(f"missing {n}")
    lines.append("OK: no regressions" if rep["ok"] else
                 f"FAILED: {len(rep['regressions'])} benchmark(s) slower by more than {rep['tolerance']:.0%}")
    return "\n".join(lines)
