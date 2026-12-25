"""Jupyter kernels for the Data Science Workspace (notebooks and the Python console).

Each notebook (and each user's console) gets its own IPython kernel process, started with the
Hub's interpreter so ``import mlpilot`` works, in a per-workspace working directory. The kernel's
environment carries ``AC_HUB_URL``, ``AC_HUB_TOKEN`` (a short-lived token of the user, revoked
when the kernel stops) and ``AC_HUB_WORKSPACE``, so ``mlpilot.hub.client.HubClient()`` inside a
notebook logs runs, registers models and reads datasets as that user, with that user's role.

Running code on the Hub machine is a deliberate choice of the operator: kernels start only when
the Hub runs with ``AC_HUB_NOTEBOOKS=1`` (``AC_HUB_MAX_KERNELS``, ``AC_HUB_KERNELS_PER_USER`` and
``AC_HUB_KERNEL_IDLE`` seconds bound them). Each kernel is held to its own folder: in a bubblewrap
sandbox on Linux, else by a guard in Python (``AC_HUB_KERNEL_SANDBOX``, see :mod:`mlpilot.hub.sandbox`).
"""

from __future__ import annotations

import json
import logging
import os
import queue
import re
import sys
import tempfile
import threading
import time
import uuid
from pathlib import Path

log = logging.getLogger("mlpilot.hub.kernels")

# Hub settings and credentials never reach user code: the database URL, storage and cloud keys, API keys, tokens.
_SECRET_NAME = re.compile(r"(TOKEN|SECRET|PASSW|PASSPHRASE|CREDENTIAL|API_?KEY|ACCESS_?KEY|PRIVATE_?KEY|_KEY$|^KEY$|"
                          r"AUTH|COOKIE|SESSION|DATABASE_URL|_DSN$|CONNECTION_STRING|SAS$)", re.I)
_SECRET_PREFIX = ("AC_HUB_", "AWS_", "AZURE_", "GOOGLE_APPLICATION_CREDENTIALS", "GCP_", "VAULT_", "DATABRICKS_",
                  "SNOWFLAKE_", "PGPASS", "MYSQL_PWD", "KUBECONFIG", "DOCKER_AUTH", "NPM_", "PYPI_", "TWINE_")


def kernel_env(base, extra: dict) -> dict:
    """The environment of a notebook or console kernel: the Hub's environment without anything secret-looking (by
    name), plus ``extra`` (the user's own short-lived token, the workspace, kernel settings). An operator can let
    named variables through with ``AC_HUB_KERNEL_ENV_ALLOW`` (comma-separated)."""
    allow = {x.strip() for x in str(base.get("AC_HUB_KERNEL_ENV_ALLOW", "")).split(",") if x.strip()}
    out = {k: v for k, v in base.items()
           if k in allow or not (_SECRET_NAME.search(k) or k.upper().startswith(_SECRET_PREFIX))}
    out.update(extra)
    return out
_ANSI = re.compile(r"\x1b\[[0-9;]*[A-Za-z]")
_KEEP = ("text/plain", "text/html", "text/markdown", "image/png", "image/jpeg", "image/svg+xml", "application/json")
_MAX_TEXT = 200_000
_MAX_IMAGE = 6_000_000


def enabled() -> bool:
    return os.environ.get("AC_HUB_NOTEBOOKS") == "1"


def _spec_dir(name: str = "mlpilot-python") -> Path:
    """A kernelspec that runs the Hub's own interpreter (so the kernel has mlpilot and its deps). In a sandbox a
    signal can't reach the kernel, so interrupts go as messages."""
    d = Path(tempfile.gettempdir()) / "mlpilot-kernelspec" / name
    d.mkdir(parents=True, exist_ok=True)
    spec = {"argv": [sys.executable, "-m", "ipykernel_launcher", "-f", "{connection_file}"],
            "display_name": "MLPilot (Python)", "language": "python"}
    if name.endswith("-sandboxed"):
        spec["interrupt_mode"] = "message"
    f = d / "kernel.json"
    if not f.exists() or json.loads(f.read_text()) != spec:
        f.write_text(json.dumps(spec))
    return d.parent


class Execution:
    def __init__(self, code: str):
        self.id = uuid.uuid4().hex
        self.code = code
        self.status = "queued"              # queued | running | ok | error | aborted
        self.outputs: list[dict] = []
        self.execution_count: int | None = None
        self.started: float | None = None
        self.finished: float | None = None

    def to_dict(self) -> dict:
        return {"id": self.id, "status": self.status, "outputs": self.outputs, "execution_count": self.execution_count,
                "seconds": round((self.finished or time.time()) - self.started, 3) if self.started else None}


def _clean(data: dict) -> dict:
    out = {}
    for k in _KEEP:
        v = data.get(k)
        if v is None:
            continue
        if isinstance(v, list):
            v = "".join(v)
        if k.startswith("image/") and isinstance(v, str) and len(v) > _MAX_IMAGE:
            continue
        if isinstance(v, str) and k.startswith("text/") and len(v) > _MAX_TEXT:
            v = v[:_MAX_TEXT] + "\n… (output truncated)"
        out[k] = v
    return out


def _redacted(content: dict, secrets: tuple) -> dict:
    """Notebook output with secrets (tokens, keys, passwords) replaced by [redacted]."""
    from ..redact import redact
    out = dict(content)
    if "text" in out:
        out["text"] = redact(out["text"], secrets)
    if "evalue" in out:
        out["evalue"] = redact(out["evalue"], secrets)
    if "traceback" in out:
        out["traceback"] = [redact(x, secrets) for x in out.get("traceback") or []]
    if isinstance(out.get("data"), dict):
        out["data"] = {k: redact(v, secrets) if isinstance(v, str) and k.startswith("text/") else v
                       for k, v in out["data"].items()}
    return out


def _bwrap_manager():
    from jupyter_client import KernelManager

    class BwrapKernelManager(KernelManager):
        """Starts the kernel inside bubblewrap, seeing only its own folder (see :mod:`mlpilot.hub.sandbox`)."""
        sandbox_cwd = None

        def format_kernel_cmd(self, extra_arguments=None):
            from .sandbox import bwrap_argv, limited_argv
            return bwrap_argv(limited_argv(super().format_kernel_cmd(extra_arguments)), self.sandbox_cwd)
    return BwrapKernelManager


def _limited_manager():
    from jupyter_client import KernelManager

    class LimitedKernelManager(KernelManager):
        """Starts the kernel with operating-system resource limits (see :mod:`mlpilot.hub.sandbox`)."""
        sandbox_cwd = None

        def format_kernel_cmd(self, extra_arguments=None):
            from .sandbox import limited_argv
            return limited_argv(super().format_kernel_cmd(extra_arguments))
    return LimitedKernelManager


class _LazyBwrap:
    def __call__(self, *a, **k):
        return _bwrap_manager()(*a, **k)


_BwrapKernelManager = _LazyBwrap()


class KernelSession:
    def __init__(self, owner_id: str, workspace: str, key: str, env: dict, cwd: Path, on_close=None, startup: str | None = None):
        from jupyter_client import KernelManager
        from jupyter_client.kernelspec import KernelSpecManager
        self.id = uuid.uuid4().hex
        self.owner_id, self.workspace, self.key = owner_id, workspace, key
        self.on_close = on_close
        self.closed = False
        # values the kernel holds that must never show up in its output (its Hub token, for one)
        self._secrets = tuple(str(v) for k, v in env.items()
                              if any(w in k.upper() for w in ("TOKEN", "SECRET", "PASSWORD", "KEY")) and v)
        self.started_at = self.last_used = time.time()
        self.executions: dict[str, Execution] = {}
        self._queue: queue.Queue = queue.Queue()
        self._busy = False
        self._shell = threading.Lock()            # one reader of the shell channel at a time
        from . import sandbox
        cwd.mkdir(parents=True, exist_ok=True)
        cwd = cwd.resolve()
        self.cwd = cwd
        self.sandbox = sandbox.mode()
        sandbox.check_isolation(self.sandbox)
        self.cell_seconds = sandbox.limits()["cell_seconds"]
        name = "mlpilot-python-sandboxed" if self.sandbox == "bwrap" else "mlpilot-python"
        ksm = KernelSpecManager(kernel_dirs=[str(_spec_dir(name))])
        manager = _BwrapKernelManager if self.sandbox == "bwrap" else KernelManager if os.name == "nt" else _limited_manager()
        self.km = manager(kernel_name=name, kernel_spec_manager=ksm)
        self.km.sandbox_cwd = cwd
        self.km.connection_file = str(cwd / f".kernel-{self.id[:12]}.json")     # inside the kernel's own folder
        if os.name != "nt":                       # Unix sockets in the working directory, not loopback TCP
            self.km.transport = "ipc"
            self.km.ip = str(cwd / f".kernel-{self.id[:12]}")
        full_env = kernel_env(os.environ, {**env, "PYTHONUNBUFFERED": "1",
                                           "MPLBACKEND": "module://matplotlib_inline.backend_inline"})
        if self.sandbox != "off":
            full_env.update(sandbox.kernel_env(cwd, self.sandbox))
        pkg_root = str(Path(__file__).resolve().parents[2])        # the kernel imports the same mlpilot as the Hub
        full_env["PYTHONPATH"] = os.pathsep.join([*sandbox.pythonpath(self.sandbox), pkg_root,
                                                  *[p for p in full_env.get("PYTHONPATH", "").split(os.pathsep) if p]])
        self.km.start_kernel(env=full_env, cwd=str(cwd))
        self.kc = self.km.blocking_client()
        self.kc.start_channels()
        try:
            self.kc.wait_for_ready(timeout=90)
            if startup:                               # e.g. `hub` and `ws` ready to use; not in the history
                self._run(Execution(startup), silent=True)
        except Exception:
            self.shutdown()
            raise
        threading.Thread(target=self._worker, daemon=True, name=f"kernel-{self.id[:8]}").start()

    @property
    def state(self) -> str:
        if self.closed:
            return "dead"
        return "busy" if self._busy or not self._queue.empty() else "idle"

    def submit(self, code: str) -> Execution:
        ex = Execution(code)
        self.executions[ex.id] = ex
        if len(self.executions) > 500:                     # keep the newest results only
            for old in list(self.executions)[:100]:
                self.executions.pop(old, None)
        self.last_used = time.time()
        self._queue.put(ex)
        return ex

    def _worker(self):
        while not self.closed:
            try:
                ex = self._queue.get(timeout=0.5)
            except queue.Empty:
                continue
            self._busy = True
            try:
                with self._shell:
                    self._run(ex)
            except Exception as exc:  # noqa: BLE001 - the kernel died or the channel broke
                ex.status = "error"
                ex.outputs.append({"output_type": "error", "ename": type(exc).__name__, "evalue": str(exc), "traceback": []})
            finally:
                ex.finished = time.time()
                self._busy = False
                self.last_used = time.time()

    def _run(self, ex: Execution, silent: bool = False):
        ex.status, ex.started = "running", time.time()
        msg_id = self.kc.execute(ex.code, silent=silent, store_history=not silent, allow_stdin=False)
        limit = getattr(self, "cell_seconds", 0) or 0
        interrupted_at = None
        while not self.closed:
            if limit and not silent and interrupted_at is None and time.time() - ex.started > limit:
                interrupted_at = time.time()
                ex.outputs.append({"output_type": "error", "ename": "TimeLimit",
                                   "evalue": f"Stopped: a cell may run for {limit:g} s on this Hub (AC_HUB_KERNEL_CELL_SECONDS)",
                                   "traceback": []})
                self.km.interrupt_kernel()
            if interrupted_at is not None and time.time() - interrupted_at > 10:
                self.km.restart_kernel(now=True)         # it ignored the interrupt
                ex.status = "error"
                return
            try:
                msg = self.kc.get_iopub_msg(timeout=0.5)
            except queue.Empty:
                if not self.km.is_alive():
                    raise RuntimeError("The kernel stopped (it may have run out of memory). Restart it to continue.") from None
                continue
            if msg.get("parent_header", {}).get("msg_id") != msg_id:
                continue
            t, c = msg["msg_type"], msg["content"]
            if t == "status" and c.get("execution_state") == "idle":
                break
            c = _redacted(c, self._secrets)
            if t == "execute_input":
                ex.execution_count = c.get("execution_count")
            elif t == "stream":
                text = c.get("text", "")
                last = ex.outputs[-1] if ex.outputs else None
                if last and last["output_type"] == "stream" and last["name"] == c.get("name"):
                    if len(last["text"]) < _MAX_TEXT:
                        last["text"] += text
                else:
                    ex.outputs.append({"output_type": "stream", "name": c.get("name", "stdout"), "text": text})
            elif t in ("execute_result", "display_data"):
                o = {"output_type": t, "data": _clean(c.get("data", {})), "metadata": {}}
                if t == "execute_result":
                    o["execution_count"] = c.get("execution_count")
                ex.outputs.append(o)
            elif t == "error":
                ex.outputs.append({"output_type": "error", "ename": c.get("ename", ""), "evalue": c.get("evalue", ""),
                                   "traceback": [_ANSI.sub("", line) for line in c.get("traceback", [])]})
            elif t == "clear_output":
                ex.outputs.clear()
        status = "ok"
        deadline = time.time() + 5
        while time.time() < deadline:
            try:
                reply = self.kc.get_shell_msg(timeout=1)
            except queue.Empty:
                break
            if reply.get("parent_header", {}).get("msg_id") == msg_id:
                status = reply["content"].get("status", "ok")
                if ex.execution_count is None:
                    ex.execution_count = reply["content"].get("execution_count")
                break
        ex.status = "error" if status == "error" else "aborted" if status == "aborted" else "ok"

    def interrupt(self):
        self.km.interrupt_kernel()

    def restart(self):
        while not self._queue.empty():
            try:
                self._queue.get_nowait().status = "aborted"
            except queue.Empty:
                break
        self.km.restart_kernel(now=True)
        self.kc.wait_for_ready(timeout=90)
        self.last_used = time.time()

    def complete(self, code: str, cursor: int) -> dict:
        """Tab completion (runs on the shell channel; only when the kernel is idle)."""
        t0 = time.time()
        while self.state != "idle" and time.time() - t0 < 2:     # a cell that is just finishing
            time.sleep(0.05)
        none = {"matches": [], "cursor_start": cursor, "cursor_end": cursor}
        if self.state != "idle" or not self._shell.acquire(timeout=1):
            return none
        try:
            msg_id = self.kc.complete(code, cursor)
            # the first completion in a kernel loads Jedi and fills its cache (kept per user and workspace, in the
            # kernel's folder), which can take several seconds on a busy machine: keep waiting until the deadline
            # (it used to give up after the first quiet second, so the first Tab press showed nothing)
            deadline = time.time() + 20
            while time.time() < deadline:
                try:
                    reply = self.kc.get_shell_msg(timeout=max(0.1, min(1.0, deadline - time.time())))
                except queue.Empty:
                    continue
                if reply.get("parent_header", {}).get("msg_id") == msg_id:
                    c = reply["content"]
                    return {"matches": c.get("matches", [])[:50], "cursor_start": c.get("cursor_start", cursor),
                            "cursor_end": c.get("cursor_end", cursor)}
            return none
        finally:
            self._shell.release()

    def shutdown(self):
        if self.closed:
            return
        self.closed = True
        try:
            self.kc.stop_channels()
        except Exception:  # noqa: BLE001
            pass
        try:
            self.km.shutdown_kernel(now=True)
        except Exception:  # noqa: BLE001
            pass
        if self.on_close:
            try:
                self.on_close(self)
            except Exception:  # noqa: BLE001 - never block a shutdown, but say why cleanup failed
                log.exception("kernel %s: cleanup after shutdown failed", self.id)

    def to_dict(self) -> dict:
        return {"id": self.id, "key": self.key, "workspace": self.workspace, "state": self.state,
                "started_at": self.started_at, "last_used": self.last_used, "idle_seconds": round(time.time() - self.last_used),
                "sandbox": getattr(self, "sandbox", "off")}


class KernelPool:
    """All kernels of a Hub process, with per-user and total limits and an idle culler."""

    def __init__(self):
        self.sessions: dict[str, KernelSession] = {}
        self.lock = threading.Lock()
        self.max_total = int(os.environ.get("AC_HUB_MAX_KERNELS", "20"))
        self.max_per_user = int(os.environ.get("AC_HUB_KERNELS_PER_USER", "5"))
        self.idle = float(os.environ.get("AC_HUB_KERNEL_IDLE", "3600"))
        threading.Thread(target=self._cull, daemon=True, name="kernel-culler").start()

    def find(self, owner_id: str, workspace: str, key: str) -> KernelSession | None:
        with self.lock:
            return next((k for k in self.sessions.values() if k.owner_id == owner_id and k.workspace == workspace
                         and k.key == key and not k.closed), None)

    def start(self, owner_id: str, workspace: str, key: str, env: dict, cwd: Path, on_close=None,
              startup: str | None = None) -> KernelSession:
        with self.lock:
            live = [k for k in self.sessions.values() if not k.closed]
            if len(live) >= self.max_total:
                raise RuntimeError(f"The Hub is running its maximum of {self.max_total} kernels; stop one first")
            if sum(1 for k in live if k.owner_id == owner_id) >= self.max_per_user:
                raise RuntimeError(f"You have {self.max_per_user} kernels running; stop one first")
        ks = KernelSession(owner_id, workspace, key, env, cwd, on_close, startup)
        with self.lock:
            self.sessions[ks.id] = ks
        return ks

    def get(self, sid: str) -> KernelSession | None:
        k = self.sessions.get(sid)
        return k if k is not None and not k.closed else None

    def stop(self, sid: str):
        k = self.sessions.pop(sid, None)
        if k:
            k.shutdown()

    def list(self, owner_id: str | None = None) -> list[KernelSession]:
        return [k for k in self.sessions.values() if not k.closed and (owner_id is None or k.owner_id == owner_id)]

    def _cull(self):
        while True:
            time.sleep(30)
            now = time.time()
            for sid, k in list(self.sessions.items()):
                if k.closed or (k.state == "idle" and now - k.last_used > self.idle):
                    self.stop(sid)

    def shutdown_all(self):
        for sid in list(self.sessions):
            self.stop(sid)
