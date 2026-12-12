"""Load testing for model endpoints and the Hub, with SLO gates for CI.

>>> rep = load_test("http://127.0.0.1:8000/predict", method="POST", body={"records": [row]},
...                 duration=60, concurrency=32, rate=500, slo={"p95_ms": 50, "error_rate": 0.001})
>>> print(rep.summary()); rep.passed

    mlpilot loadtest http://127.0.0.1:8000/predict -X POST -d @row.json --rate 500 --duration 60 \\
        --p95-ms 50 --max-error-rate 0.001 --out load.json      # exit code 1 when an SLO fails

* **Open model** (``rate``): requests are scheduled at a fixed rate and latency is measured from
  each request's *scheduled* start, so a slow server can't hide its queueing (no "coordinated
  omission"). **Closed model** (no ``rate``): ``concurrency`` connections send back to back.
* One keep-alive connection per worker thread (standard library only).
* The report has throughput, error rate, latency percentiles (response and service time), a
  per-second timeline and the SLO verdicts.
"""

from __future__ import annotations

import http.client
import json
import threading
import time
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from urllib.parse import urlsplit

import numpy as np


@dataclass
class LoadReport:
    url: str
    method: str
    duration_s: float
    concurrency: int
    target_rate: float | None
    requests: int
    ok: int
    errors: dict
    rps: float
    latency_ms: dict              # response time (from the scheduled start): p50 p90 p95 p99 max mean
    service_ms: dict              # time on the wire only
    timeline: list = field(default_factory=list)
    slo: dict = field(default_factory=dict)
    verdicts: list = field(default_factory=list)

    @property
    def error_rate(self) -> float:
        return 0.0 if not self.requests else (self.requests - self.ok) / self.requests

    @property
    def passed(self) -> bool:
        return all(v["ok"] for v in self.verdicts)

    def to_dict(self) -> dict:
        return {**self.__dict__, "error_rate": self.error_rate, "passed": self.passed}

    def save(self, path) -> None:
        with open(path, "w", encoding="utf-8") as f:
            json.dump(self.to_dict(), f, indent=2)

    def summary(self) -> str:
        lat = self.latency_ms
        lines = [f"{self.method} {self.url}: {self.requests:,} requests in {self.duration_s:.1f}s ({self.rps:,.1f}/s"
                 + (f", target {self.target_rate:,.0f}/s" if self.target_rate else f", {self.concurrency} connections") + ")",
                 f"  errors {self.error_rate:.3%}" + (f" {dict(self.errors)}" if self.errors else ""),
                 f"  latency ms  p50 {lat.get('p50', 0):.1f}  p90 {lat.get('p90', 0):.1f}  p95 {lat.get('p95', 0):.1f}  "
                 f"p99 {lat.get('p99', 0):.1f}  max {lat.get('max', 0):.1f}"]
        for v in self.verdicts:
            lines.append(f"  {'PASS' if v['ok'] else 'FAIL'}  {v['slo']}: {v['actual']} (limit {v['limit']})")
        return "\n".join(lines)


def _pct(values) -> dict:
    if not len(values):
        return {}
    a = np.asarray(values) * 1000
    return {"p50": float(np.percentile(a, 50)), "p90": float(np.percentile(a, 90)), "p95": float(np.percentile(a, 95)),
            "p99": float(np.percentile(a, 99)), "max": float(a.max()), "mean": float(a.mean())}


def load_test(url: str, *, method: str = "GET", body=None, headers: dict | None = None, duration: float = 30.0, concurrency: int = 16,
              rate: float | None = None, warmup: float = 1.0, timeout: float = 10.0, slo: dict | None = None,
              ok_status=range(200, 300)) -> LoadReport:
    """Hit ``url`` for ``duration`` seconds (after ``warmup``) and report; see the module docstring.

    ``slo`` keys: ``p50_ms``, ``p95_ms``, ``p99_ms``, ``error_rate`` (a fraction), ``min_rps``."""
    parts = urlsplit(url)
    if parts.scheme not in ("http", "https"):
        raise ValueError("url must be http:// or https://")
    path = (parts.path or "/") + (f"?{parts.query}" if parts.query else "")
    payload = body if isinstance(body, (bytes, type(None))) else (body.encode() if isinstance(body, str) else json.dumps(body).encode())
    hdrs = {"Connection": "keep-alive", **({"Content-Type": "application/json"} if payload and not isinstance(body, (bytes, str)) else {}),
            **(headers or {})}
    conn_cls = http.client.HTTPSConnection if parts.scheme == "https" else http.client.HTTPConnection
    lock = threading.Lock()
    results: list[tuple[float, float, float, object]] = []      # (scheduled, service s, response s, status or error)
    counter = {"i": 0}
    t_start = time.perf_counter() + warmup
    t_end = t_start + duration
    stop = threading.Event()

    t_begin = time.perf_counter()

    def next_slot() -> float:
        """Closed model: now. Open model: the i-th slot of a fixed-rate schedule (warm-up included)."""
        with lock:
            i = counter["i"]
            counter["i"] += 1
        return time.perf_counter() if rate is None else t_begin + i / rate

    def worker():
        conn = None
        while not stop.is_set():
            sched = next_slot()
            if rate is not None:
                wait = sched - time.perf_counter()
                if wait > 0:
                    time.sleep(wait)
            if sched >= t_end:
                break
            t0 = time.perf_counter()
            status: object
            try:
                if conn is None:
                    conn = conn_cls(parts.hostname, parts.port, timeout=timeout)
                conn.request(method, path, body=payload, headers=hdrs)
                resp = conn.getresponse()
                resp.read()
                status = resp.status
                if resp.getheader("Connection", "").lower() == "close":
                    conn.close()
                    conn = None
            except Exception as exc:  # noqa: BLE001 - every failure is a data point
                status = type(exc).__name__
                try:
                    if conn is not None:
                        conn.close()
                finally:
                    conn = None
            t1 = time.perf_counter()
            if sched >= t_start:                                  # warm-up requests don't count
                with lock:
                    results.append((sched, t1 - t0, t1 - (sched if rate is not None else t0), status))
        if conn is not None:
            conn.close()

    threads = [threading.Thread(target=worker, daemon=True) for _ in range(max(1, concurrency))]
    for t in threads:
        t.start()
    while time.perf_counter() < t_end:
        time.sleep(0.05)
    stop.set()
    for t in threads:
        t.join(timeout + 5)
    elapsed = duration
    oks = [r for r in results if isinstance(r[3], int) and r[3] in ok_status]
    errs = Counter(str(r[3]) for r in results if not (isinstance(r[3], int) and r[3] in ok_status))
    per_sec: dict = defaultdict(list)
    for r in results:
        per_sec[int(r[0] - t_start)].append(r)
    timeline = [{"second": s, "requests": len(rs), "errors": sum(1 for r in rs if not (isinstance(r[3], int) and r[3] in ok_status)),
                 "p95_ms": float(np.percentile([r[2] for r in rs], 95) * 1000)} for s, rs in sorted(per_sec.items())]
    rep = LoadReport(url=url, method=method, duration_s=elapsed, concurrency=concurrency, target_rate=rate, requests=len(results),
                     ok=len(oks), errors=dict(errs), rps=len(results) / elapsed, latency_ms=_pct([r[2] for r in oks]),
                     service_ms=_pct([r[1] for r in oks]), timeline=timeline, slo=dict(slo or {}))
    checks = {"p50_ms": ("latency p50 ms", lambda: rep.latency_ms.get("p50", float("inf")), "max"),
              "p95_ms": ("latency p95 ms", lambda: rep.latency_ms.get("p95", float("inf")), "max"),
              "p99_ms": ("latency p99 ms", lambda: rep.latency_ms.get("p99", float("inf")), "max"),
              "error_rate": ("error rate", lambda: rep.error_rate, "max"), "min_rps": ("throughput /s", lambda: rep.rps, "min")}
    for k, limit in (slo or {}).items():
        if k not in checks:
            raise ValueError(f"Unknown SLO {k!r}; use {sorted(checks)}")
        label, get, kind = checks[k]
        actual = get()
        rep.verdicts.append({"slo": label, "limit": limit, "actual": round(actual, 4),
                             "ok": actual <= limit if kind == "max" else actual >= limit})
    return rep
