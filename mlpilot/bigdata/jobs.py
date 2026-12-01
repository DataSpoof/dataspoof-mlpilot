"""Fault-tolerant jobs: checkpoints, retries, recovery, dead letters, validation gates, audit.

>>> job = Job("clean_events", ds, clean_fn, "s3://lake/events_clean/", backend="auto", config={"version": 3})
>>> job.run()                 # a crash at 80 % ... run() again (or Job.resume(output)) continues at 80 %

Each partition is processed by a worker that reads it straight from storage, applies the function,
passes the validation gates and writes ``part-<id>.parquet`` atomically (temp file + rename), so a
retried or re-run task never duplicates output (idempotent). Progress lives in the **job manifest**
(``<output>/_job/manifest.json``):

* dataset URI, fingerprint and version; the input file manifest (path, size, modification stamp);
* partition ids and their files / row groups; the processing config and the function's name;
* code and package versions; model versions you register;
* completed / failed tasks with attempts, durations, rows and bytes; checkpoint and output locations.

``events.jsonl`` is the append-only audit log. With ``on_error="dead_letter"`` a failing partition is
bisected until the bad records are isolated: good rows are written, failing rows go to
``_job/dead_letter/<id>.jsonl`` with the error. ``max_failed_fraction`` decides whether a job with
failed partitions ends as ``partial`` or ``failed``. ``Job.cancel(output)`` stops a running job safely.
"""

from __future__ import annotations

import dataclasses
import datetime as dt
import getpass
import json
import os
import platform
import socket
import time
import uuid
from pathlib import Path
from typing import Any, Callable

import polars as pl


def _now() -> str:
    return dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds")


def _versions() -> dict:
    import importlib.metadata as md
    out: dict = {"python": platform.python_version(), "platform": platform.platform()}
    for pkg in ("dataspoof-mlpilot", "polars", "pyarrow", "numpy", "scikit-learn", "dask", "ray", "pyspark", "torch"):
        try:
            out[pkg] = md.version(pkg)
        except md.PackageNotFoundError:
            pass
    try:
        import subprocess
        out["git_commit"] = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True, timeout=5).stdout.strip() or None
    except Exception:  # noqa: BLE001
        pass
    return out


class _Out:
    """Output location helper (local or fsspec)."""

    def __init__(self, uri: str, storage_options: dict | None = None):
        import fsspec
        self.uri = str(uri).rstrip("/")
        self.fs, self.root = fsspec.core.url_to_fs(self.uri, **(storage_options or {}))
        self.fs.makedirs(f"{self.root}/_job", exist_ok=True)

    def path(self, *parts) -> str:
        return "/".join([self.root, *parts])

    def exists(self, *parts) -> bool:
        return self.fs.exists(self.path(*parts))

    def read_json(self, *parts, default=None):
        p = self.path(*parts)
        if not self.fs.exists(p):
            return default
        with self.fs.open(p, "r", encoding="utf-8") as fh:
            return json.load(fh)

    def write_json(self, data, *parts):
        p = self.path(*parts)
        tmp = p + f".{uuid.uuid4().hex[:8]}.tmp"
        with self.fs.open(tmp, "w", encoding="utf-8") as fh:
            json.dump(data, fh, indent=1, default=str)
        self.fs.mv(tmp, p)

    def append_line(self, record: dict, *parts):
        p = self.path(*parts)
        line = json.dumps(record, default=str) + "\n"
        protocols = self.fs.protocol if isinstance(self.fs.protocol, (list, tuple)) else [self.fs.protocol]
        if "file" in protocols or "local" in protocols:
            with self.fs.open(p, "a", encoding="utf-8") as fh:
                fh.write(line)
            return
        old = ""                                     # object stores can't append: rewrite the (small) log
        if self.fs.exists(p):
            with self.fs.open(p, "r", encoding="utf-8") as fh:
                old = fh.read()
        with self.fs.open(p, "w", encoding="utf-8") as fh:
            fh.write(old + line)

    def write_parquet_atomic(self, df: pl.DataFrame, *parts) -> int:
        p = self.path(*parts)
        tmp = p + f".{uuid.uuid4().hex[:8]}.tmp"
        with self.fs.open(tmp, "wb") as fh:
            df.write_parquet(fh, compression="zstd")
        self.fs.mv(tmp, p)
        return int(self.fs.info(p).get("size") or 0)


@dataclasses.dataclass
class TaskResult:
    partition: str
    status: str                  # done / failed / skipped
    rows_in: int = 0
    rows_out: int = 0
    bytes_in: int = 0
    bytes_out: int = 0
    seconds: float = 0.0
    attempts: int = 1
    dead_letters: int = 0
    error: str | None = None
    output: str | None = None
    worker: str | None = None


class ValidationError(RuntimeError):
    pass


class _PartitionTask:
    """Picklable unit of work shipped to any back-end: read -> transform -> validate -> write."""

    def __init__(self, dataset, fn, out_uri: str, storage_options, columns, filter, gates, on_error: str, min_split: int,
                 attempts: int):
        self.dataset, self.fn, self.out_uri, self.storage_options = dataset, fn, out_uri, storage_options
        self.columns, self.filter, self.gates, self.on_error, self.min_split = columns, filter, gates, on_error, min_split
        self.attempts = attempts

    def _apply(self, df: pl.DataFrame) -> pl.DataFrame:
        res = self.fn.transform(df) if hasattr(self.fn, "transform") else self.fn(df)
        if res is None:
            return pl.DataFrame()
        if not isinstance(res, pl.DataFrame):
            res = pl.DataFrame(res)
        return res

    def _bisect(self, df: pl.DataFrame, bad: list) -> list:
        """Process a frame; on failure split it in halves, then row by row below ``min_split`` rows, so only
        the records that really fail end up in the dead-letter queue."""
        try:
            return [self._apply(df)]
        except Exception as exc:  # noqa: BLE001
            if df.height <= 1:
                if df.height == 1:
                    bad.append({"record": df.row(0, named=True), "error": f"{type(exc).__name__}: {exc}"})
                return []
            if df.height <= self.min_split:
                out = []
                for i in range(df.height):
                    row = df.slice(i, 1)
                    try:
                        out.append(self._apply(row))
                    except Exception as e2:  # noqa: BLE001
                        bad.append({"record": row.row(0, named=True), "error": f"{type(e2).__name__}: {e2}"})
                return out
            half = df.height // 2
            return self._bisect(df.slice(0, half), bad) + self._bisect(df.slice(half), bad)

    def __call__(self, part) -> TaskResult:
        out = _Out(self.out_uri, self.storage_options)
        worker = f"{socket.gethostname()}:{os.getpid()}"
        if out.exists("_job", "CANCEL"):
            return TaskResult(part.id, "skipped", error="cancelled", worker=worker)
        t0 = time.perf_counter()
        df = self.dataset.read_partition(part, columns=self.columns, filter=self.filter)
        bad: list = []
        if self.on_error == "dead_letter":
            pieces = self._bisect(df, bad)
            res = pl.concat(pieces, how="diagonal_relaxed") if pieces else pl.DataFrame()
        else:
            res = self._apply(df)
        for gate in self.gates:
            verdict = gate(res)
            if verdict is False or (isinstance(verdict, str) and verdict):
                raise ValidationError(f"validation gate {getattr(gate, '__name__', 'gate')} rejected partition {part.id}: "
                                      f"{verdict if isinstance(verdict, str) else 'returned False'}")
        written = out.write_parquet_atomic(res, f"part-{part.id}.parquet") if res.width else 0
        if bad:                                    # one file per partition, written whole (object stores can't append)
            out.fs.makedirs(out.path("_job", "dead_letter"), exist_ok=True)
            lines = "".join(json.dumps({"partition": part.id, **b, "at": _now()}, default=str) + "\n" for b in bad)
            with out.fs.open(out.path("_job", "dead_letter", f"{part.id}.jsonl"), "w", encoding="utf-8") as fh:
                fh.write(lines)
        return TaskResult(part.id, "done", df.height, res.height, part.bytes, written, round(time.perf_counter() - t0, 3),
                          dead_letters=len(bad), output=out.path(f"part-{part.id}.parquet") if res.width else None, worker=worker)


class Job:
    def __init__(self, name: str, dataset, fn: Callable, output: str, *, backend: str = "auto", workers: int | None = None,
                 partition_size: Any = None, columns=None, filter=None, config: dict | None = None, gates=None,
                 retries: int = 2, timeout: float | None = None, on_error: str = "fail", max_failed_fraction: float = 0.0,
                 min_split: int = 64, models: dict | None = None, storage_options: dict | None = None, tenant: str | None = None,
                 quota=None, executor=None, monitor=None):
        if on_error not in ("fail", "dead_letter"):
            raise ValueError("on_error must be 'fail' or 'dead_letter'")
        self.name, self.dataset, self.fn, self.output = name, dataset, fn, str(output).rstrip("/")
        self.backend, self.workers, self.partition_size = backend, workers, partition_size
        self.columns, self.filter, self.config = columns, filter, config or {}
        self.gates = list(gates or [])
        self.retries, self.timeout, self.on_error = retries, timeout, on_error
        self.max_failed_fraction, self.min_split, self.models = max_failed_fraction, min_split, models or {}
        self.storage_options = storage_options or {}
        self.tenant, self.quota, self.executor, self.monitor = tenant, quota, executor, monitor
        self.out = _Out(self.output, self.storage_options)

    # -- manifest ------------------------------------------------------------------
    def _event(self, kind: str, **data):
        rec = {"at": _now(), "job": self.name, "event": kind, **data}
        self.out.append_line(rec, "_job", "events.jsonl")
        if self.monitor is not None:
            self.monitor.event(rec)

    def _manifest(self, parts) -> dict:
        prev = self.out.read_json("_job", "manifest.json", default=None)
        fp = self.dataset.fingerprint()
        inputs = {f.path: f.fingerprint for f in self.dataset.files}
        if prev and prev.get("dataset", {}).get("fingerprint") == fp and prev.get("config") == self.config:
            return prev
        completed = {}
        if prev:                                 # inputs or config changed: keep only partitions whose inputs are unchanged
            old_inputs = prev.get("inputs", {})
            same_cfg = prev.get("config") == self.config
            for pid, info in prev.get("completed", {}).items():
                files = prev["partitions"].get(pid, {}).get("files", [])
                if same_cfg and files and all(inputs.get(f) == old_inputs.get(f) for f in files):
                    completed[pid] = info
            self._event("inputs_changed", kept=len(completed), previously=len(prev.get("completed", {})))
        return {
            "job": self.name, "job_id": (prev or {}).get("job_id") or uuid.uuid4().hex, "created_at": (prev or {}).get("created_at") or _now(),
            "tenant": self.tenant, "owner": _user(),
            "dataset": {"uri": self.dataset.uri, "fingerprint": fp, "version": getattr(self.dataset, "version", None),
                        "files": len(self.dataset.files), "bytes": self.dataset.total_bytes},
            "inputs": inputs,
            "partitions": {p.id: p.to_dict() for p in parts},
            "config": self.config, "function": getattr(self.fn, "__qualname__", type(self.fn).__name__),
            "columns": self.columns, "filter": repr(self.filter) if self.filter is not None else None,
            "versions": _versions(), "models": self.models,
            "completed": completed, "failed": {}, "status": "running",
            "checkpoints": self.out.path("_job"), "output": self.output,
        }

    # -- running -------------------------------------------------------------------
    def run(self) -> "JobReport":
        from .executor import Executor
        from .planner import plan
        t0 = time.perf_counter()
        part_size = self.partition_size
        if part_size is None:
            part_size = plan(self.dataset, operation="map").partition_bytes
        parts = self.dataset.partitions(part_size)
        manifest = self._manifest(parts)
        manifest["status"] = "running"
        manifest["started_at"] = _now()
        manifest["partitions"] = {p.id: p.to_dict() for p in parts}
        todo = [p for p in parts if p.id not in manifest["completed"]]
        if self.quota is not None:
            self.quota.check_job(self.tenant, bytes_=sum(p.bytes for p in todo), workers=self.workers)
        self.out.write_json(manifest, "_job", "manifest.json")
        if self.out.exists("_job", "CANCEL"):
            self.out.fs.rm(self.out.path("_job", "CANCEL"))
        self._event("started", partitions=len(parts), todo=len(todo), resumed=len(parts) - len(todo))
        task = _PartitionTask(self.dataset, self.fn, self.output, self.storage_options, self.columns, self.filter, self.gates,
                              self.on_error, self.min_split, self.retries + 1)
        ex = self.executor or Executor.create(self.backend, workers=self.workers)
        results: list = []
        cancelled = False
        try:
            for i, res in ex.imap(task, todo, retries=self.retries, timeout=self.timeout):
                part = todo[i]
                if isinstance(res, BaseException):
                    tr = TaskResult(part.id, "failed", error=str(res)[:2000], attempts=self.retries + 1)
                    manifest["failed"][part.id] = dataclasses.asdict(tr)
                    self._event("task_failed", partition=part.id, error=tr.error)
                elif res.status == "skipped":
                    cancelled = True
                    continue
                else:
                    tr = res
                    manifest["completed"][part.id] = dataclasses.asdict(tr)
                    manifest["failed"].pop(part.id, None)
                    self._event("task_done", partition=part.id, rows_in=tr.rows_in, rows_out=tr.rows_out, seconds=tr.seconds,
                                dead_letters=tr.dead_letters, worker=tr.worker)
                results.append(tr)
                if self.monitor is not None:
                    self.monitor.task(tr, total=len(parts), done=len(manifest["completed"]))
                if len(results) % 8 == 0:
                    self.out.write_json(manifest, "_job", "manifest.json")
                if self.out.exists("_job", "CANCEL"):
                    cancelled = True
                    break
        finally:
            if self.executor is None:
                ex.shutdown()
        n_failed = len(manifest["failed"])
        if cancelled:
            status = "cancelled"
        elif n_failed == 0:
            status = "succeeded"
        elif n_failed / max(1, len(parts)) <= self.max_failed_fraction:
            status = "partial"
        else:
            status = "failed"
        manifest["status"] = status
        manifest["finished_at"] = _now()
        manifest["seconds"] = round(time.perf_counter() - t0, 3)
        self.out.write_json(manifest, "_job", "manifest.json")
        self._event("finished", status=status, failed=n_failed, seconds=manifest["seconds"])
        report = JobReport.from_manifest(manifest)
        if status == "failed":
            raise JobFailed(report)
        return report

    @staticmethod
    def cancel(output: str, storage_options: dict | None = None):
        """Ask a running job to stop after its in-flight tasks (completed work is kept)."""
        out = _Out(output, storage_options)
        with out.fs.open(out.path("_job", "CANCEL"), "w") as fh:
            fh.write(_now())

    @staticmethod
    def status(output: str, storage_options: dict | None = None) -> "JobReport":
        m = _Out(output, storage_options).read_json("_job", "manifest.json")
        if m is None:
            raise FileNotFoundError(f"no job manifest under {output}")
        return JobReport.from_manifest(m)

    @staticmethod
    def events(output: str, storage_options: dict | None = None) -> pl.DataFrame:
        out = _Out(output, storage_options)
        p = out.path("_job", "events.jsonl")
        if not out.fs.exists(p):
            return pl.DataFrame()
        with out.fs.open(p, "r", encoding="utf-8") as fh:
            return pl.DataFrame([json.loads(line) for line in fh if line.strip()], infer_schema_length=None)

    @staticmethod
    def dead_letters(output: str, storage_options: dict | None = None) -> pl.DataFrame:
        out = _Out(output, storage_options)
        rows = []
        d = out.path("_job", "dead_letter")
        if out.fs.exists(d):
            for p in out.fs.ls(d, detail=False):
                with out.fs.open(p, "r", encoding="utf-8") as fh:
                    rows += [json.loads(line) for line in fh if line.strip()]
        return pl.DataFrame([{"partition": r["partition"], "error": r["error"], "record": json.dumps(r["record"], default=str)}
                             for r in rows], schema={"partition": pl.String, "error": pl.String, "record": pl.String})

    def result(self) -> "pl.LazyFrame":
        """A lazy frame over the job's output parts (schemas merged: inputs may have evolved)."""
        return job_output(self.output, self.storage_options)


def job_output(output: str, storage_options: dict | None = None) -> pl.LazyFrame:
    """All output parts of a job as one lazy frame, with evolving schemas merged by column name."""
    out = _Out(output, storage_options)
    parts = sorted(p for p in out.fs.glob(out.path("part-*.parquet")))
    if not parts:
        return pl.LazyFrame()
    proto = out.fs.protocol if isinstance(out.fs.protocol, str) else out.fs.protocol[0]
    full = [p if proto in ("file", "local") else f"{proto}://{p}" for p in parts]
    return pl.concat([pl.scan_parquet(p, storage_options=storage_options or None) for p in full], how="diagonal_relaxed")


def _user() -> str:
    try:
        return os.environ.get("AC_USER") or getpass.getuser()
    except Exception:  # noqa: BLE001
        return "unknown"


@dataclasses.dataclass
class JobReport:
    job: str
    status: str
    partitions: int
    completed: int
    failed: int
    rows_in: int
    rows_out: int
    bytes_in: int
    bytes_out: int
    dead_letters: int
    seconds: float | None
    throughput_rows_s: float | None
    skew: float | None
    manifest: dict

    @classmethod
    def from_manifest(cls, m: dict) -> "JobReport":
        done = list(m.get("completed", {}).values())
        secs = [d["seconds"] for d in done if d.get("seconds")]
        rows_in = sum(d.get("rows_in", 0) for d in done)
        total_secs = m.get("seconds")
        import statistics
        skew = round(max(secs) / statistics.median(secs), 3) if len(secs) > 1 and statistics.median(secs) > 0 else None
        return cls(m["job"], m.get("status", "unknown"), len(m.get("partitions", {})), len(done), len(m.get("failed", {})),
                   rows_in, sum(d.get("rows_out", 0) for d in done), sum(d.get("bytes_in", 0) for d in done),
                   sum(d.get("bytes_out", 0) for d in done), sum(d.get("dead_letters", 0) for d in done), total_secs,
                   round(rows_in / total_secs, 1) if total_secs else None, skew, m)

    def summary(self) -> str:
        from .memory import format_size
        lines = [f"job '{self.job}': {self.status} - {self.completed}/{self.partitions} partitions, {self.failed} failed",
                 f"  rows {self.rows_in:,} -> {self.rows_out:,}, read {format_size(self.bytes_in)}, wrote {format_size(self.bytes_out)}"]
        if self.seconds is not None:
            lines.append(f"  {self.seconds:.2f}s, {self.throughput_rows_s or 0:,.0f} rows/s"
                         + (f", task skew {self.skew}x (slowest / median)" if self.skew else ""))
        if self.dead_letters:
            lines.append(f"  {self.dead_letters} record(s) in the dead-letter queue")
        return "\n".join(lines)

    def __repr__(self) -> str:
        return self.summary()


class JobFailed(RuntimeError):
    def __init__(self, report: JobReport):
        super().__init__(report.summary())
        self.report = report


def resume(output: str, dataset, fn, **kw) -> JobReport:
    """Continue a job from its manifest (same as running it again with the same output)."""
    m = _Out(output, kw.get("storage_options")).read_json("_job", "manifest.json") or {}
    return Job(m.get("job", "job"), dataset, fn, output, config=m.get("config", {}), **kw).run()


__all__ = ["Job", "JobReport", "JobFailed", "ValidationError", "resume", "job_output"]
