"""Distributed job observability: why was a job slow, expensive or unsuccessful?

``JobMonitor`` is passed to ``Job(..., monitor=mon)``. It records task events and samples the machine
(CPU, RAM, disk and network I/O, GPU memory) in the background, and exposes:

* ``metrics()`` - bytes read / written, rows, rows / s, partitions done / failed, retries, task latency
  percentiles, worker imbalance and data skew (slowest vs median task), peak RAM, CPU %, GB processed,
  cost per job and per GB (``cost_per_core_hour=`` / ``cost_per_gpu_hour=``);
* ``prometheus()`` - the Prometheus text exposition format (``serve_prometheus(port)`` serves it, or
  push to a Pushgateway with ``push_prometheus(url)``); Grafana reads it from Prometheus;
* OpenTelemetry spans for the job and every task when ``opentelemetry`` is configured (``otel=True``);
* ``dashboard(path)`` - a single-file HTML job dashboard (workers, data processed, CPU, failed tasks,
  throughput over time, slowest partitions).
"""

from __future__ import annotations

import dataclasses
import html
import json
import statistics
import threading
import time
from pathlib import Path

from .memory import format_size


class JobMonitor:
    def __init__(self, job: str = "job", *, sample_every: float = 1.0, cost_per_core_hour: float | None = None,
                 cost_per_gpu_hour: float | None = None, workers: int | None = None, otel: bool = False):
        self.job, self.sample_every = job, sample_every
        self.cost_core, self.cost_gpu, self.workers = cost_per_core_hour, cost_per_gpu_hour, workers
        self.tasks: list = []
        self.events: list = []
        self.samples: list = []
        self.started = time.time()
        self.finished: float | None = None
        self.total_partitions = 0
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._sample_loop, daemon=True)
        self._thread.start()
        self._tracer = None
        self._spans: dict = {}
        if otel:
            try:
                from opentelemetry import trace
                self._tracer = trace.get_tracer("mlpilot.bigdata")
                self._job_span = self._tracer.start_span(f"job:{job}")
            except ImportError:
                self._tracer = None

    # -- sampling ----------------------------------------------------------------
    def _sample_loop(self):
        try:
            import psutil
        except ImportError:
            return
        psutil.cpu_percent(interval=None)
        io0 = psutil.disk_io_counters()
        net0 = psutil.net_io_counters()
        while not self._stop.wait(self.sample_every):
            vm = psutil.virtual_memory()
            io, net = psutil.disk_io_counters(), psutil.net_io_counters()
            s = {"t": round(time.time() - self.started, 2), "cpu": psutil.cpu_percent(interval=None), "ram_used": vm.used,
                 "ram_pct": vm.percent,
                 "disk_read": (io.read_bytes - io0.read_bytes) if io and io0 else 0,
                 "disk_write": (io.write_bytes - io0.write_bytes) if io and io0 else 0,
                 "net_recv": (net.bytes_recv - net0.bytes_recv) if net and net0 else 0,
                 "net_sent": (net.bytes_sent - net0.bytes_sent) if net and net0 else 0,
                 "done": len([t for t in self.tasks if t["status"] == "done"])}
            try:
                import torch
                if torch.cuda.is_available():
                    s["gpu_mem"] = int(torch.cuda.memory_allocated())
            except ImportError:
                pass
            self.samples.append(s)

    # -- hooks called by Job ----------------------------------------------------------
    def event(self, rec: dict):
        self.events.append(rec)
        if rec.get("event") == "started":
            self.total_partitions = rec.get("partitions", 0)
        if rec.get("event") == "finished":
            self.close()

    def task(self, result, *, total: int, done: int):
        d = dataclasses.asdict(result) if dataclasses.is_dataclass(result) and not isinstance(result, type) else dict(result)
        d["at"] = round(time.time() - self.started, 3)
        self.tasks.append(d)
        self.total_partitions = total
        if self._tracer is not None:
            span = self._tracer.start_span(f"task:{d['partition']}")
            for k in ("rows_in", "rows_out", "bytes_in", "bytes_out", "seconds", "status"):
                if d.get(k) is not None:
                    span.set_attribute(k, d[k])
            span.end()

    def close(self):
        if self.finished is None:
            self.finished = time.time()
            self._stop.set()
            if self._tracer is not None:
                self._job_span.end()

    # -- results ----------------------------------------------------------------------
    def metrics(self) -> dict:
        done = [t for t in self.tasks if t["status"] == "done"]
        failed = [t for t in self.tasks if t["status"] == "failed"]
        secs = sorted(t["seconds"] for t in done if t.get("seconds"))
        elapsed = (self.finished or time.time()) - self.started
        bytes_in = sum(t.get("bytes_in", 0) for t in done)
        rows = sum(t.get("rows_in", 0) for t in done)
        workers = sorted({t.get("worker") for t in done if t.get("worker")})
        per_worker = {w: sum(1 for t in done if t.get("worker") == w) for w in workers}
        cpu = [s["cpu"] for s in self.samples] or [0.0]
        n_workers = self.workers or max(1, len(workers))
        core_hours = elapsed / 3600 * n_workers
        cost = None
        if self.cost_core is not None:
            cost = core_hours * self.cost_core + (elapsed / 3600 * (self.cost_gpu or 0))
        pct = (lambda q: secs[min(len(secs) - 1, int(q * len(secs)))] if secs else None)  # noqa: E731
        return {"job": self.job, "elapsed_s": round(elapsed, 3), "partitions_total": self.total_partitions,
                "partitions_done": len(done), "partitions_failed": len(failed), "rows": rows,
                "rows_per_s": round(rows / elapsed, 1) if elapsed else None, "bytes_read": bytes_in,
                "bytes_written": sum(t.get("bytes_out", 0) for t in done), "gb_per_hour": round(bytes_in / 1e9 / (elapsed / 3600), 3) if elapsed else None,
                "task_p50_s": pct(0.5), "task_p95_s": pct(0.95), "task_max_s": secs[-1] if secs else None,
                "skew": round(secs[-1] / statistics.median(secs), 3) if len(secs) > 1 and statistics.median(secs) else None,
                "workers_seen": len(workers), "worker_imbalance": round(max(per_worker.values()) / max(1, statistics.mean(per_worker.values())), 3)
                if per_worker else None, "retries_or_failures": len(failed), "dead_letters": sum(t.get("dead_letters", 0) for t in done),
                "cpu_avg_pct": round(statistics.mean(cpu), 1), "cpu_max_pct": round(max(cpu), 1),
                "ram_peak": max((s["ram_used"] for s in self.samples), default=None),
                "disk_read": max((s["disk_read"] for s in self.samples), default=0), "disk_write": max((s["disk_write"] for s in self.samples), default=0),
                "net_bytes": max((s["net_recv"] + s["net_sent"] for s in self.samples), default=0),
                "cost": round(cost, 4) if cost is not None else None,
                "cost_per_gb": round(cost / (bytes_in / 1e9), 4) if cost is not None and bytes_in else None}

    def prometheus(self) -> str:
        m = self.metrics()
        lines = []
        for k, v in m.items():
            if isinstance(v, (int, float)) and v is not None and k != "job":
                name = f"mlpilot_job_{k}"
                lines.append(f"# TYPE {name} gauge")
                lines.append(f'{name}{{job="{self.job}"}} {float(v)}')
        return "\n".join(lines) + "\n"

    def serve_prometheus(self, port: int = 9108):
        """Expose ``/metrics`` for Prometheus to scrape (background thread)."""
        from http.server import BaseHTTPRequestHandler, HTTPServer
        mon = self

        class H(BaseHTTPRequestHandler):
            def do_GET(self):  # noqa: N802
                body = mon.prometheus().encode()
                self.send_response(200 if self.path.startswith("/metrics") else 404)
                self.send_header("Content-Type", "text/plain; version=0.0.4")
                self.end_headers()
                self.wfile.write(body)

            def log_message(self, *a):
                pass
        srv = HTTPServer(("127.0.0.1", port), H)
        threading.Thread(target=srv.serve_forever, daemon=True).start()
        return srv

    def push_prometheus(self, gateway: str, *, job_label: str | None = None):
        """Push the metrics to a Prometheus Pushgateway (batch jobs)."""
        import urllib.request
        url = f"{gateway.rstrip('/')}/metrics/job/{job_label or self.job}"
        req = urllib.request.Request(url, data=self.prometheus().encode(), method="PUT", headers={"Content-Type": "text/plain"})
        with urllib.request.urlopen(req, timeout=10) as r:  # noqa: S310 - user-supplied gateway
            return r.status

    def dashboard(self, path) -> Path:
        """A single-file HTML dashboard of the job."""
        m = self.metrics()
        cards = [("Workers", m["workers_seen"] or self.workers or 1), ("Data processed", format_size(m["bytes_read"])),
                 ("CPU utilization", f"{m['cpu_avg_pct']:.0f}%"), ("Failed tasks", m["partitions_failed"]),
                 ("Partitions", f"{m['partitions_done']}/{m['partitions_total']}"), ("Rows / s", f"{(m['rows_per_s'] or 0):,.0f}"),
                 ("Elapsed", f"{m['elapsed_s']:.1f}s"), ("Cost / GB", f"${m['cost_per_gb']}" if m["cost_per_gb"] is not None else "-")]
        card_html = "".join(f"<div class='k'><div class='v'>{html.escape(str(v))}</div><div class='l'>{html.escape(k)}</div></div>"
                            for k, v in cards)
        slow = sorted((t for t in self.tasks if t.get("seconds")), key=lambda t: -t["seconds"])[:10]
        rows = "".join(f"<tr><td>{html.escape(t['partition'])}</td><td>{t['seconds']:.2f}s</td><td>{t.get('rows_in', 0):,}</td>"
                       f"<td>{html.escape(str(t.get('worker') or ''))}</td><td>{html.escape(t['status'])}</td></tr>" for t in slow)
        series = json.dumps([[s["t"], s["cpu"], s["done"]] for s in self.samples])
        page = f"""<!doctype html><meta charset="utf-8"><title>MLPilot job {html.escape(self.job)}</title>
<style>body{{font-family:system-ui;margin:24px;color:#1d1d1f}}.ks{{display:flex;gap:12px;flex-wrap:wrap}}.k{{border:1px solid #ddd;
border-radius:10px;padding:14px 18px;min-width:150px}}.v{{font-size:28px;font-weight:600}}.l{{color:#666;font-size:13px}}
td,th{{border-bottom:1px solid #eee;padding:4px 10px;text-align:left}}canvas{{border:1px solid #eee;border-radius:8px}}</style>
<h1>Distributed job: {html.escape(self.job)}</h1><div class="ks">{card_html}</div>
<h2>CPU % and partitions completed over time</h2><canvas id="c" width="900" height="220"></canvas>
<h2>Slowest partitions</h2><table><tr><th>partition</th><th>time</th><th>rows</th><th>worker</th><th>status</th></tr>{rows}</table>
<h2>All metrics</h2><pre>{html.escape(json.dumps(m, indent=1, default=str))}</pre>
<script>const S={series};const c=document.getElementById('c').getContext('2d');const W=900,H=220;
if(S.length){{const tm=Math.max(...S.map(s=>s[0]))||1,dm=Math.max(...S.map(s=>s[2]))||1;
c.strokeStyle='#2a6fdb';c.beginPath();S.forEach((s,i)=>{{const x=s[0]/tm*W,y=H-s[1]/100*H;i?c.lineTo(x,y):c.moveTo(x,y)}});c.stroke();
c.strokeStyle='#2a9d8f';c.beginPath();S.forEach((s,i)=>{{const x=s[0]/tm*W,y=H-s[2]/dm*H;i?c.lineTo(x,y):c.moveTo(x,y)}});c.stroke();}}</script>"""
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(page, encoding="utf-8")
        return p
