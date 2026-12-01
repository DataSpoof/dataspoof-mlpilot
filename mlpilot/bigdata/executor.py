"""MLPilot Distributed Execution Engine (MDEE): one interface, pluggable back-ends.

``Executor.create("auto" | "local" | "dask" | "ray" | "spark", workers=...)`` returns an object with

* ``map(fn, items, *, retries=, timeout=)`` -> results in order (tasks run in parallel, failures retried),
* ``imap(fn, items)`` -> ``(index, result | exception)`` as tasks finish, with at most ``max_in_flight``
  tasks queued (backpressure: the producer waits for workers),
* ``shutdown()``.

Back-ends: ``LocalExecutor`` (threads or processes, memory-aware concurrency), ``DaskExecutor``
(``dask.distributed``: a local cluster or ``DASK_SCHEDULER_ADDRESS``), ``RayExecutor`` (``ray``: local or
``RAY_ADDRESS``, CPU / GPU resources per task) and ``SparkExecutor`` (tasks as a Spark RDD; also gives a
``SparkSession`` for SQL / lake formats). The scheduler is the back-end's; MLPilot adds retries,
timeouts, resource tags and recovery on top (see ``jobs``).
"""

from __future__ import annotations

import concurrent.futures as cf
import os
import time
import traceback
from typing import Any, Callable


class TaskError(RuntimeError):
    def __init__(self, index: int, message: str, tb: str = ""):
        super().__init__(f"task {index}: {message}")
        self.index, self.message, self.tb = index, message, tb


def _ram_per_worker(workers: int) -> int | str:
    """Total RAM split evenly across local worker processes (Dask's own ``auto`` splits by thread count)."""
    try:
        import psutil
        return int(psutil.virtual_memory().total * 0.9 / max(1, workers))
    except ImportError:
        return "auto"


def _call_with_retries(fn, item, retries: int, backoff: float):
    last = None
    for attempt in range(retries + 1):
        try:
            return fn(item)
        except MemoryError:
            raise                                    # resized by the caller, not blindly retried
        except Exception as exc:  # noqa: BLE001
            last = exc
            if attempt < retries:
                time.sleep(backoff * (2 ** attempt))
    raise last  # type: ignore[misc]


class Executor:
    name = "base"

    def __init__(self, workers: int | None = None):
        self.workers = workers or os.cpu_count() or 1

    @staticmethod
    def create(backend: str = "auto", **kw) -> "Executor":
        if backend == "auto":
            from .planner import available_backends
            av = available_backends()
            backend = "ray" if av["ray_cluster"] and av["ray"] else "dask" if av["dask_cluster"] and av["dask"] else "local"
        return {"local": LocalExecutor, "dask": DaskExecutor, "ray": RayExecutor, "spark": SparkExecutor}[backend](**kw)

    def imap(self, fn: Callable, items, *, retries: int = 2, backoff: float = 0.5, timeout: float | None = None):
        raise NotImplementedError

    def map(self, fn: Callable, items, *, retries: int = 2, backoff: float = 0.5, timeout: float | None = None,
            raise_errors: bool = True) -> list:
        items = list(items)
        out: list = [None] * len(items)
        for i, res in self.imap(fn, items, retries=retries, backoff=backoff, timeout=timeout):
            if isinstance(res, BaseException) and raise_errors:
                raise res
            out[i] = res
        return out

    def shutdown(self):
        pass

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.shutdown()

    def info(self) -> dict:
        return {"backend": self.name, "workers": self.workers}


class LocalExecutor(Executor):
    """Threads (default: I/O and NumPy / Polars / Arrow work release the GIL) or processes."""

    name = "local"

    def __init__(self, workers: int | None = None, *, processes: bool = False, max_in_flight: int | None = None,
                 memory_limit=None, task_memory=None):
        super().__init__(workers)
        if memory_limit is not None and task_memory is not None:
            from .memory import MemoryBudget, parse_size
            budget = MemoryBudget(memory_limit=memory_limit, workers=self.workers, task_memory=task_memory)
            self.workers = budget.concurrency_for(parse_size(task_memory))
        self.processes = processes
        self.max_in_flight = max_in_flight or self.workers * 2
        self._pool = (cf.ProcessPoolExecutor if processes else cf.ThreadPoolExecutor)(max_workers=self.workers)

    def imap(self, fn, items, *, retries: int = 2, backoff: float = 0.5, timeout: float | None = None):
        it = iter(enumerate(items))
        pending: dict = {}

        def submit_next():
            try:
                i, item = next(it)
            except StopIteration:
                return False
            pending[self._pool.submit(_call_with_retries, fn, item, retries, backoff)] = (i, time.monotonic())
            return True
        for _ in range(self.max_in_flight):
            if not submit_next():
                break
        while pending:
            done, _ = cf.wait(list(pending), timeout=1.0, return_when=cf.FIRST_COMPLETED)
            now = time.monotonic()
            if timeout is not None:
                for fut, (i, t0) in list(pending.items()):
                    if fut not in done and now - t0 > timeout:
                        fut.cancel()
                        del pending[fut]
                        yield i, TaskError(i, f"timed out after {timeout}s")
                        submit_next()
            for fut in done:
                i, _ = pending.pop(fut)
                try:
                    yield i, fut.result()
                except BaseException as exc:  # noqa: BLE001
                    yield i, TaskError(i, f"{type(exc).__name__}: {exc}", traceback.format_exc())
                submit_next()

    def shutdown(self):
        self._pool.shutdown(wait=False, cancel_futures=True)


class DaskExecutor(Executor):
    """Dask distributed: connects to ``address`` / ``DASK_SCHEDULER_ADDRESS`` or starts a local cluster."""

    name = "dask"

    def __init__(self, workers: int | None = None, *, address: str | None = None, threads_per_worker: int = 1,
                 memory_limit="auto", processes: bool = False, max_in_flight: int | None = None):
        try:
            from distributed import Client, LocalCluster
        except ImportError as exc:
            raise ImportError("the Dask back-end needs: pip install 'dask[distributed]'") from exc
        super().__init__(workers)
        address = address or os.environ.get("DASK_SCHEDULER_ADDRESS")
        if address:
            self.client = Client(address)
            self.cluster = None
        else:
            if memory_limit == "auto":
                # Threaded (in-process) workers share the driver's RSS, so Dask's per-worker pause threshold would
                # trip on the driver's own memory and stall forever: disable it there. Process workers split RAM.
                memory_limit = 0 if not processes else _ram_per_worker(self.workers)
            self.cluster = LocalCluster(n_workers=self.workers, threads_per_worker=threads_per_worker, processes=processes,
                                        memory_limit=memory_limit, dashboard_address=None)
            self.client = Client(self.cluster)
        self.max_in_flight = max_in_flight or self.workers * 4

    def imap(self, fn, items, *, retries: int = 2, backoff: float = 0.5, timeout: float | None = None):
        from distributed import as_completed
        it = iter(enumerate(items))
        index: dict = {}
        ac = as_completed()
        for _ in range(self.max_in_flight):
            try:
                i, item = next(it)
            except StopIteration:
                break
            fut = self.client.submit(_call_with_retries, fn, item, 0, backoff, retries=retries, pure=False)
            index[fut.key] = i
            ac.add(fut)
        for fut in ac:
            i = index.pop(fut.key)
            try:
                yield i, fut.result(timeout=timeout)
            except BaseException as exc:  # noqa: BLE001
                yield i, TaskError(i, f"{type(exc).__name__}: {exc}")
            try:
                j, item = next(it)
                nf = self.client.submit(_call_with_retries, fn, item, 0, backoff, retries=retries, pure=False)
                index[nf.key] = j
                ac.add(nf)
            except StopIteration:
                pass

    def info(self) -> dict:
        return {"backend": self.name, "workers": len(self.client.scheduler_info().get("workers", {})),
                "dashboard": getattr(self.client, "dashboard_link", None)}

    def shutdown(self):
        self.client.close()
        if self.cluster is not None:
            self.cluster.close()


class RayExecutor(Executor):
    """Ray: ``address`` / ``RAY_ADDRESS`` or a local Ray; ``num_gpus`` / ``num_cpus`` per task."""

    name = "ray"

    def __init__(self, workers: int | None = None, *, address: str | None = None, num_cpus: float = 1, num_gpus: float = 0,
                 max_in_flight: int | None = None, runtime_env: dict | None = None):
        try:
            import ray
        except ImportError as exc:
            raise ImportError("the Ray back-end needs: pip install 'ray[data]'") from exc
        super().__init__(workers)
        self.ray = ray
        if not ray.is_initialized():
            kw: dict = {"ignore_reinit_error": True, "include_dashboard": False, "log_to_driver": False}
            address = address or os.environ.get("RAY_ADDRESS")
            if address:
                kw["address"] = address
            else:
                kw["num_cpus"] = self.workers
            if runtime_env:
                kw["runtime_env"] = runtime_env
            ray.init(**kw)
            self._owns = True
        else:
            self._owns = False
        self.num_cpus, self.num_gpus = num_cpus, num_gpus
        self.max_in_flight = max_in_flight or self.workers * 2

    def imap(self, fn, items, *, retries: int = 2, backoff: float = 0.5, timeout: float | None = None):
        ray = self.ray
        remote = ray.remote(num_cpus=self.num_cpus, num_gpus=self.num_gpus, max_retries=retries,
                            retry_exceptions=True)(_call_with_retries)
        it = iter(enumerate(items))
        refs: dict = {}
        for _ in range(self.max_in_flight):
            try:
                i, item = next(it)
            except StopIteration:
                break
            refs[remote.remote(fn, item, 0, backoff)] = i
        while refs:
            done, _ = ray.wait(list(refs), num_returns=1, timeout=timeout)
            if not done:
                for r, i in list(refs.items()):
                    ray.cancel(r, force=True)
                    yield i, TaskError(i, f"timed out after {timeout}s")
                refs.clear()
                break
            for r in done:
                i = refs.pop(r)
                try:
                    yield i, ray.get(r)
                except BaseException as exc:  # noqa: BLE001
                    yield i, TaskError(i, f"{type(exc).__name__}: {exc}")
                try:
                    j, item = next(it)
                    refs[remote.remote(fn, item, 0, backoff)] = j
                except StopIteration:
                    pass

    def info(self) -> dict:
        res = self.ray.cluster_resources()
        return {"backend": self.name, "cpus": res.get("CPU"), "gpus": res.get("GPU", 0), "nodes": len(self.ray.nodes())}

    def shutdown(self):
        if self._owns:
            self.ray.shutdown()


class SparkExecutor(Executor):
    """Spark: tasks distributed as an RDD (``map``), and ``self.session`` for Spark SQL, Delta / Iceberg / Hudi."""

    name = "spark"

    def __init__(self, workers: int | None = None, *, master: str | None = None, app_name: str = "mlpilot",
                 config: dict | None = None):
        try:
            from pyspark.sql import SparkSession
        except ImportError as exc:
            raise ImportError("the Spark back-end needs: pip install pyspark (and Java 17+)") from exc
        super().__init__(workers)
        b = SparkSession.builder.appName(app_name).master(master or os.environ.get("SPARK_MASTER") or f"local[{self.workers}]")
        for k, v in (config or {}).items():
            b = b.config(k, v)
        self.session = b.getOrCreate()

    def imap(self, fn, items, *, retries: int = 2, backoff: float = 0.5, timeout: float | None = None):
        items = list(items)

        def safe(pair):
            i, item = pair
            try:
                return i, _call_with_retries(fn, item, retries, backoff)
            except Exception as exc:  # noqa: BLE001
                return i, TaskError(i, f"{type(exc).__name__}: {exc}")
        rdd = self.session.sparkContext.parallelize(list(enumerate(items)), numSlices=max(1, min(len(items), self.workers * 4)))
        yield from rdd.map(safe).collect()

    def shutdown(self):
        self.session.stop()


def run_partitions(fn: Callable, partitions, *, backend: str = "auto", workers: int | None = None, **kw) -> list:
    """Convenience: ``fn(partition)`` for every partition on a back-end, results in order."""
    with Executor.create(backend, workers=workers) as ex:
        return ex.map(fn, partitions, **kw)


def describe(executor: Any) -> dict:
    return executor.info() if hasattr(executor, "info") else {"backend": "unknown"}
