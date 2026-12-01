"""Distributed workflows: DAGs of tasks with dependencies, parallelism, dynamic fan-out, resources,
priorities, retries, cancellation, schedules, versioning, tenants and cost limits.

>>> wf = Workflow("daily_events", tenant="acme", max_cost=20.0, resources={"cpu": 8, "gpu": 2})
>>> wf.task("ingest", ingest_fn, resources={"cpu": 2})
>>> wf.task("profile", profile_fn, after=["ingest"], priority=5)
>>> wf.map("embed", embed_fn, over=lambda results: results["ingest"]["partitions"], after=["ingest"],
...        resources={"gpu": 1})                                 # dynamic: one task per partition
>>> wf.task("report", report_fn, after=["profile", "embed"])
>>> run = wf.run("runs/daily", workers=8)                        # resumable: completed tasks are skipped
>>> wf.to_airflow("dags/daily_events.py"); wf.to_argo("argo/daily_events.yaml")

Each task function receives ``results`` - a dict of upstream task results - and returns a JSON-able
value. The scheduler runs ready tasks in parallel (highest priority first) within the resource pool
(``cpu`` / ``gpu`` / ``memory`` units), retries failures with back-off, records everything in
``<run_dir>/state.json`` + ``events.jsonl``, and stops cleanly on ``Workflow.cancel(run_dir)``.
"""

from __future__ import annotations

import concurrent.futures as cf
import dataclasses
import datetime as dt
import hashlib
import inspect
import json
import time
import traceback
from pathlib import Path
from typing import Callable


def _now() -> str:
    return dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds")


@dataclasses.dataclass
class TaskSpec:
    name: str
    fn: Callable
    after: list
    resources: dict
    priority: int = 0
    retries: int = 2
    timeout: float | None = None
    cost: float = 0.0                 # estimated cost units of one run (for cost-aware execution)
    over: Callable | None = None      # dynamic fan-out: results -> list of items


class WorkflowCancelled(RuntimeError):
    pass


class Workflow:
    def __init__(self, name: str, *, tenant: str | None = None, max_cost: float | None = None, resources: dict | None = None):
        self.name, self.tenant, self.max_cost = name, tenant, max_cost
        self.pool = {"cpu": 4, "gpu": 0, "memory": 16, **(resources or {})}
        self.tasks: dict = {}

    # -- definition --------------------------------------------------------------
    def task(self, name: str, fn: Callable, *, after=(), resources: dict | None = None, priority: int = 0, retries: int = 2,
             timeout: float | None = None, cost: float = 0.0):
        self.tasks[name] = TaskSpec(name, fn, list(after), {"cpu": 1, **(resources or {})}, priority, retries, timeout, cost)
        return self

    def map(self, name: str, fn: Callable, *, over: Callable, after=(), **kw):
        """A dynamic task: ``over(results)`` yields items at run time; ``fn(item, results)`` runs once per item."""
        self.task(name, fn, after=after, **kw)
        self.tasks[name].over = over
        return self

    def validate(self):
        for t in self.tasks.values():
            for d in t.after:
                if d not in self.tasks:
                    raise ValueError(f"task '{t.name}' depends on unknown task '{d}'")
            short = {k: v for k, v in t.resources.items() if v > self.pool.get(k, 0)}
            if short:
                raise ValueError(f"task '{t.name}' needs {short} but the workflow's pool is {self.pool}: "
                                 f"pass Workflow(..., resources={{...}}) with enough capacity")
        seen, stack = set(), set()

        def visit(n):
            if n in stack:
                raise ValueError(f"cycle through '{n}'")
            if n in seen:
                return
            stack.add(n)
            for d in self.tasks[n].after:
                visit(d)
            stack.discard(n)
            seen.add(n)
        for n in self.tasks:
            visit(n)
        return True

    def version(self) -> str:
        """Content hash of the DAG (structure, settings and task code) - changes when the workflow does."""
        h = hashlib.sha256()
        for t in sorted(self.tasks.values(), key=lambda t: t.name):
            h.update(json.dumps([t.name, t.after, t.resources, t.priority, t.retries, t.cost], sort_keys=True).encode())
            try:
                h.update(inspect.getsource(t.fn).encode())
            except (OSError, TypeError):
                h.update(getattr(t.fn, "__qualname__", repr(t.fn)).encode())
        return h.hexdigest()[:16]

    # -- running -------------------------------------------------------------------
    @staticmethod
    def cancel(run_dir):
        Path(run_dir, "CANCEL").write_text(_now(), encoding="utf-8")

    def run(self, run_dir, *, workers: int = 4, quota=None) -> dict:
        self.validate()
        run_dir = Path(run_dir)
        run_dir.mkdir(parents=True, exist_ok=True)
        (run_dir / "CANCEL").unlink(missing_ok=True)
        state_p = run_dir / "state.json"
        state = json.loads(state_p.read_text(encoding="utf-8")) if state_p.exists() else {}
        if state.get("version") not in (None, self.version()):
            self._log(run_dir, "workflow_changed", old=state.get("version"), new=self.version())
            state["tasks"] = {k: v for k, v in state.get("tasks", {}).items() if v.get("status") == "done" and k in self.tasks}
        state.update({"workflow": self.name, "version": self.version(), "tenant": self.tenant, "started_at": _now()})
        state.setdefault("tasks", {})
        if quota is not None:
            quota.check_job(self.tenant, workers=workers)
        results = {k: v["result"] for k, v in state["tasks"].items() if v.get("status") == "done"}
        spent = sum(v.get("cost", 0) for v in state["tasks"].values() if v.get("status") == "done")
        free = dict(self.pool)
        running: dict = {}
        self._log(run_dir, "started", resumed=len(results))
        with cf.ThreadPoolExecutor(max_workers=workers) as pool:
            while True:
                if (run_dir / "CANCEL").exists():
                    for f in running:
                        f.cancel()
                    self._log(run_dir, "cancelled")
                    state["status"] = "cancelled"
                    break
                pending = [t for n, t in self.tasks.items() if n not in results and n not in {r[0] for r in running.values()}
                           and state["tasks"].get(n, {}).get("status") != "failed"]
                ready = sorted((t for t in pending if all(d in results for d in t.after)), key=lambda t: -t.priority)
                for t in ready:
                    if self.max_cost is not None and spent + t.cost > self.max_cost:
                        state["tasks"][t.name] = {"status": "skipped", "reason": f"cost limit {self.max_cost} reached"}
                        self._log(run_dir, "skipped_cost", task=t.name)
                        results[t.name] = None
                        continue
                    if any(free.get(k, 0) < v for k, v in t.resources.items()):
                        continue                    # wait for resources
                    for k, v in t.resources.items():
                        free[k] = free.get(k, 0) - v
                    fut = pool.submit(self._execute, t, dict(results))
                    running[fut] = (t.name, time.time())
                    self._log(run_dir, "task_started", task=t.name)
                if not running:
                    blocked = [t.name for t in pending if t.name not in results]
                    state["status"] = "succeeded" if not blocked else "failed"
                    if blocked:
                        state["blocked"] = blocked
                    break
                done, _ = cf.wait(list(running), timeout=1.0, return_when=cf.FIRST_COMPLETED)
                for fut in done:
                    name, t0 = running.pop(fut)
                    t = self.tasks[name]
                    for k, v in t.resources.items():
                        free[k] = free.get(k, 0) + v
                    ok, value, attempts, err = fut.result()
                    rec = {"status": "done" if ok else "failed", "attempts": attempts, "seconds": round(time.time() - t0, 3),
                           "finished_at": _now(), "cost": t.cost}
                    if ok:
                        rec["result"] = value
                        results[name] = value
                        spent += t.cost
                    else:
                        rec["error"] = err
                    state["tasks"][name] = rec
                    self._log(run_dir, "task_done" if ok else "task_failed", task=name, attempts=attempts, error=None if ok else err[:500])
                    state_p.write_text(json.dumps(state, indent=1, default=str), encoding="utf-8")
        state["finished_at"] = _now()
        state["cost"] = spent
        state_p.write_text(json.dumps(state, indent=1, default=str), encoding="utf-8")
        self._log(run_dir, "finished", status=state["status"])
        return state

    def _execute(self, t: TaskSpec, results: dict):
        last = ""
        for attempt in range(1, t.retries + 2):
            try:
                if t.over is not None:
                    items = list(t.over(results))
                    with cf.ThreadPoolExecutor(max_workers=max(1, min(8, len(items) or 1))) as inner:
                        futs = [inner.submit(t.fn, item, results) for item in items]
                        value = [f.result(timeout=t.timeout) for f in futs]
                else:
                    with cf.ThreadPoolExecutor(max_workers=1) as one:
                        value = one.submit(t.fn, results).result(timeout=t.timeout)
                json.dumps(value, default=str)
                return True, value, attempt, ""
            except Exception as exc:  # noqa: BLE001
                last = f"{type(exc).__name__}: {exc}\n{traceback.format_exc(limit=3)}"
                time.sleep(min(30, 0.5 * 2 ** (attempt - 1)))
        return False, None, t.retries + 1, last

    @staticmethod
    def _log(run_dir: Path, event: str, **data):
        with open(run_dir / "events.jsonl", "a", encoding="utf-8") as fh:
            fh.write(json.dumps({"at": _now(), "event": event, **data}, default=str) + "\n")

    # -- schedules -----------------------------------------------------------------
    def next_runs(self, cron: str, *, n: int = 3, start: dt.datetime | None = None) -> list:
        """Next fire times for a cron expression (``croniter`` when installed; ``@hourly`` / ``@daily`` /
        ``@weekly`` and ``*/N`` minute steps without it)."""
        start = start or dt.datetime.now(dt.timezone.utc)
        try:
            from croniter import croniter   # type: ignore[import-not-found]
            it = croniter(cron, start)
            return [it.get_next(dt.datetime) for _ in range(n)]
        except ImportError:
            step = {"@hourly": dt.timedelta(hours=1), "@daily": dt.timedelta(days=1), "@weekly": dt.timedelta(weeks=1)}.get(cron)
            if step is None and cron.startswith("*/"):
                step = dt.timedelta(minutes=int(cron.split()[0][2:]))
            if step is None:
                raise ImportError("this cron expression needs: pip install croniter") from None
            if cron in ("@hourly", "@daily", "@weekly"):   # align to the boundary, like cron
                base = start.replace(minute=0, second=0, microsecond=0)
                if cron != "@hourly":
                    base = base.replace(hour=0)
                if cron == "@weekly":                      # cron weeks start on Sunday
                    base -= dt.timedelta(days=(base.weekday() + 1) % 7)
            else:
                base = start.replace(second=0, microsecond=0)
                base -= dt.timedelta(minutes=base.minute % (step.seconds // 60 or 1))
            first = base + step
            return [first + step * i for i in range(n)]

    # -- exports ---------------------------------------------------------------------
    def to_airflow(self, path, *, schedule: str | None = "@daily", module: str = "my_workflows",
                   factory: str = "build_workflow") -> Path:
        """An Airflow DAG file: one PythonOperator per task, same dependencies, priorities and retries.
        ``module.factory()`` must return this workflow inside the Airflow worker."""
        lines = ["from datetime import datetime", "from airflow import DAG", "from airflow.operators.python import PythonOperator",
                 f"from {module} import {factory}", "", f"wf = {factory}()",
                 "", "def _run(name, **ctx):",
                 "    upstream = {t: ctx['ti'].xcom_pull(task_ids=t) for t in wf.tasks[name].after}",
                 "    return wf.tasks[name].fn(upstream)", "",
                 f"with DAG({self.name!r}, schedule={schedule!r}, start_date=datetime(2026, 1, 1), catchup=False,",
                 f"         tags=['mlpilot', {self.version()!r}]) as dag:"]
        for t in self.tasks.values():
            lines.append(f"    {t.name} = PythonOperator(task_id={t.name!r}, python_callable=_run, op_kwargs={{'name': {t.name!r}}}, "
                         f"retries={t.retries}, priority_weight={max(1, t.priority)})")
        for t in self.tasks.values():
            for d in t.after:
                lines.append(f"    {d} >> {t.name}")
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text("\n".join(lines) + "\n", encoding="utf-8")
        return p

    def to_argo(self, path, *, image: str = "dataspoof/mlpilot:latest", module: str = "my_workflows",
                factory: str = "build_workflow", namespace: str = "mlpilot") -> Path:
        """An Argo Workflows DAG (YAML): one container step per task, CPU / GPU / memory requests from ``resources``."""
        import yaml
        tasks, templates = [], []
        for t in self.tasks.values():
            res = {"cpu": str(t.resources.get("cpu", 1)), "memory": f"{int(t.resources.get('memory', 2))}Gi"}
            limits = dict(res)
            if t.resources.get("gpu"):
                limits["nvidia.com/gpu"] = str(t.resources["gpu"])
            templates.append({"name": t.name, "retryStrategy": {"limit": t.retries}, "container": {
                "image": image, "command": ["python", "-c"],
                "args": [f"from {module} import {factory}; import json; wf = {factory}(); "
                         f"print(json.dumps(wf.tasks[{t.name!r}].fn({{}}), default=str))"],
                "resources": {"requests": res, "limits": limits}}})
            tasks.append({"name": t.name, "template": t.name, **({"dependencies": t.after} if t.after else {})})
        doc = {"apiVersion": "argoproj.io/v1alpha1", "kind": "Workflow",
               "metadata": {"generateName": f"{self.name.replace('_', '-')}-", "namespace": namespace,
                            "labels": {"mlpilot/version": self.version(), **({"mlpilot/tenant": self.tenant} if self.tenant else {})}},
               "spec": {"entrypoint": "main", "templates": [{"name": "main", "dag": {"tasks": tasks}}, *templates]}}
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(yaml.safe_dump(doc, sort_keys=False), encoding="utf-8")
        return p


def status(run_dir) -> dict:
    return json.loads(Path(run_dir, "state.json").read_text(encoding="utf-8"))


__all__ = ["Workflow", "TaskSpec", "WorkflowCancelled", "status"]
