"""Python client for the Hub (standard library only).

>>> hub = HubClient("https://hub.example.com", token=os.environ["AC_HUB_TOKEN"])
>>> run = hub.start_run("churn", experiment="weekly", name="automl")
>>> hub.log(run, params={"time_budget": 60}, metrics={"test_roc_auc": 0.91})
>>> v = hub.register("churn", "churn-model", model, run_id=run["id"], metrics={"test_roc_auc": 0.91})
>>> hub.promote("churn", "churn-model", v["version"], "production", reason="beats v3")  # -> pending approval
>>> model = hub.load_model("churn", "churn-model", stage="production")

Inside a Hub notebook, ``HubClient()`` needs no arguments (the kernel is signed in as you), and

>>> df = hub.dataset("churn", "transactions")            # newest version as a Polars frame
>>> hub.sql("churn", "select segment, avg(amount) from transactions group by 1")
>>> with hub.run("churn", experiment="weekly", name="xgb", params={"depth": 6}) as run:
...     run.log(metrics={"auc": 0.91}, step=1)            # metric history per step
...     run.artifact("model-card.md", text)               # stored with the run

Runs record the notebook they came from and, when the code is in a git repository, its commit.
"""

from __future__ import annotations

import io
import json
import os
import sys
import tempfile
import urllib.error
import urllib.parse
import urllib.request
import uuid
from pathlib import Path


class HubError(Exception):
    def __init__(self, status: int, detail):
        super().__init__(f"HTTP {status}: {detail}")
        self.status, self.detail = status, detail


class HubClient:
    def __init__(self, url: str | None = None, token: str | None = None, *, timeout: float = 60.0):
        self.url = (url or os.environ.get("AC_HUB_URL", "")).rstrip("/")
        self.token = token or os.environ.get("AC_HUB_TOKEN")
        if not self.url or not self.token:
            raise ValueError("Pass url= and token= (or set AC_HUB_URL and AC_HUB_TOKEN)")
        if self.url.startswith("http://") and not urllib.parse.urlsplit(self.url).hostname in ("localhost", "127.0.0.1"):
            raise ValueError("Use https:// for a remote Hub (tokens must not travel in clear text)")
        self.timeout = timeout

    def _request(self, method: str, path: str, *, body=None, data: bytes | None = None, content_type=None,
                 raw: bool = False):
        headers = {"Authorization": f"Bearer {self.token}", "Accept": "application/json"}
        if body is not None:
            data, content_type = json.dumps(body, default=str).encode(), "application/json"
        if content_type:
            headers["Content-Type"] = content_type
        req = urllib.request.Request(self.url + path, data=data, method=method, headers=headers)
        try:
            with urllib.request.urlopen(req, timeout=self.timeout) as resp:   # noqa: S310 - http(s) only
                payload = resp.read()
                return payload if raw else (json.loads(payload) if payload else None)
        except urllib.error.HTTPError as exc:
            try:
                detail = json.loads(exc.read()).get("detail")
            except Exception:
                detail = exc.reason
            raise HubError(exc.code, detail) from None

    # identity
    def me(self) -> dict:
        return self._request("GET", "/api/me")

    # runs
    def start_run(self, workspace: str, *, experiment: str, name: str, params: dict | None = None,
                  tags: dict | None = None) -> dict:
        return self._request("POST", f"/api/workspaces/{workspace}/runs",
                             body={"experiment": experiment, "name": name, "params": params or {},
                                   "tags": {**_context_tags(), **(tags or {})}})

    def log(self, run, *, params=None, metrics=None, tags=None, datasets=None, status=None, step: int | None = None) -> dict:
        """Update a run. With ``step``, the metrics are also appended to the run's metric history."""
        run_id = run["id"] if isinstance(run, dict) else run
        body = {k: v for k, v in {"params": params, "metrics": metrics, "tags": tags, "datasets": datasets,
                                  "status": status}.items() if v is not None}
        out = self._request("PATCH", f"/api/runs/{run_id}", body=body)
        if metrics and step is not None:
            self._request("POST", f"/api/runs/{run_id}/metrics", body={"step": step, "metrics": metrics})
        return out

    def log_artifact(self, run, name: str, content) -> dict:
        """Store a file with a run (bytes, text, or a path)."""
        run_id = run["id"] if isinstance(run, dict) else run
        if isinstance(content, Path) or (isinstance(content, str) and len(content) < 1024 and Path(content).is_file()):
            content = Path(content).read_bytes()
        if isinstance(content, str):
            content = content.encode()
        q = urllib.parse.quote(name)
        return self._request("POST", f"/api/runs/{run_id}/artifacts?name={q}", data=bytes(content),
                             content_type="application/octet-stream")

    def artifacts(self, run) -> list:
        run_id = run["id"] if isinstance(run, dict) else run
        return self._request("GET", f"/api/runs/{run_id}/artifacts")

    def download_artifact(self, run, name: str) -> bytes | None:
        """The bytes of a run's artifact by name (None when the run has none by that name)."""
        run_id = run["id"] if isinstance(run, dict) else run
        a = next((x for x in self.artifacts(run_id) if x["name"] == name), None)
        return self._request("GET", f"/api/runs/{run_id}/artifacts/{a['id']}", raw=True) if a else None

    def run(self, workspace: str, *, experiment: str | None = None, name: str = "run", params: dict | None = None,
            tags: dict | None = None):
        """A run as a context manager: finished on success, ``failed`` when the block raises."""
        return _RunContext(self, workspace, experiment or os.environ.get("MLPILOT_EXPERIMENT") or "default", name, params, tags)

    # data
    def datasets(self, workspace: str) -> list:
        return self._request("GET", f"/api/workspaces/{workspace}/datasets")

    def dataset(self, workspace: str, name: str, *, version: int | None = None):
        """A dataset version as a Polars DataFrame (the newest one unless ``version`` is given)."""
        import polars as pl
        rows = [d for d in self.datasets(workspace) if d["name"] == name]
        if not rows:
            raise HubError(404, f"No dataset named {name!r} in {workspace}")
        pick = next((d for d in rows if d["version"] == version), None) if version else max(rows, key=lambda d: d["version"])
        if pick is None:
            raise HubError(404, f"{name} has no version {version}")
        blob = self._request("GET", f"/api/datasets/{pick['id']}/download", raw=True)
        return pl.read_parquet(io.BytesIO(blob))

    def dataset_by_id(self, dataset_id: str):
        import polars as pl
        return pl.read_parquet(io.BytesIO(self._request("GET", f"/api/datasets/{dataset_id}/download", raw=True)))

    def upload_dataset(self, workspace: str, name: str, df) -> dict:
        """Store a Polars / pandas frame as a new version of dataset ``name``."""
        import polars as pl
        if not isinstance(df, pl.DataFrame):
            df = pl.from_pandas(df)
        buf = io.BytesIO()
        df.write_parquet(buf)
        boundary = uuid.uuid4().hex
        body = io.BytesIO()
        body.write(f"--{boundary}\r\nContent-Disposition: form-data; name=\"name\"\r\n\r\n{name}\r\n".encode())
        body.write(f"--{boundary}\r\nContent-Disposition: form-data; name=\"file\"; filename=\"{name}.parquet\"\r\n"
                   "Content-Type: application/octet-stream\r\n\r\n".encode())
        body.write(buf.getvalue())
        body.write(f"\r\n--{boundary}--\r\n".encode())
        return self._request("POST", f"/api/workspaces/{workspace}/datasets", data=body.getvalue(),
                             content_type=f"multipart/form-data; boundary={boundary}")

    # compute (used by workers)
    def submit_training(self, workspace: str, *, name: str, dataset_id: str, target: str, spec: dict | None = None,
                        cluster_id: str | None = None, experiment: str = "training", register_as: str | None = None) -> dict:
        return self._request("POST", f"/api/workspaces/{workspace}/training-jobs", body={
            "name": name, "dataset_id": dataset_id, "target": target, "spec": spec or {}, "cluster_id": cluster_id,
            "experiment": experiment, "register_as": register_as})

    def claim(self, cluster_id: str, worker: str, kinds=None):
        body = {"worker": worker, **({"kinds": list(kinds)} if kinds else {})}
        return self._request("POST", f"/api/compute/clusters/{cluster_id}/claim", body=body)

    def job_progress(self, job_id: str, **fields) -> dict:
        return self._request("POST", f"/api/compute/jobs/{job_id}/progress", body={k: v for k, v in fields.items() if v is not None})

    def job_finish(self, job_id: str, status: str, **fields) -> dict:
        return self._request("POST", f"/api/compute/jobs/{job_id}/finish", body={"status": status, **{k: v for k, v in fields.items() if v is not None}})

    def job(self, job_id: str) -> dict:
        return self._request("GET", f"/api/compute/jobs/{job_id}")

    def heartbeat(self, cluster_id: str, worker: str, *, devices=None, version=None, backend="process") -> dict:
        return self._request("POST", f"/api/compute/clusters/{cluster_id}/heartbeat",
                             body={"worker": worker, "devices": devices or [], "version": version, "backend": backend})

    def cluster_metrics(self, cluster_id: str, points: list) -> dict:
        return self._request("POST", f"/api/compute/clusters/{cluster_id}/metrics", body={"points": points})

    def clusters(self, workspace: str) -> list:
        return self._request("GET", f"/api/workspaces/{workspace}/console/clusters")["clusters"]

    def sql(self, workspace: str, query: str, *, limit: int = 10_000):
        """Run SQL over the workspace's datasets (each is a table named after the dataset)."""
        import polars as pl
        r = self._request("POST", f"/api/workspaces/{workspace}/sql", body={"query": query, "limit": limit})
        return pl.DataFrame(r["rows"], schema=[c["name"] for c in r["columns"]], orient="row")

    def end_run(self, run, status: str = "finished") -> dict:
        return self.log(run, status=status)

    # models
    def register(self, workspace: str, name: str, model, *, run_id: str | None = None, metrics: dict | None = None,
                 description: str | None = None) -> dict:
        """Upload a fitted model (or a saved model directory) as a new version (stage ``dev``)."""
        from .storage import tar_directory
        if isinstance(model, (str, Path)):
            blob = tar_directory(model)
        else:
            with tempfile.TemporaryDirectory() as tmp:
                blob = tar_directory(model.save(Path(tmp) / "model"))
        fields = {"run_id": run_id, "metrics": json.dumps(metrics) if metrics else None, "description": description}
        boundary = uuid.uuid4().hex
        buf = io.BytesIO()
        for k, v in fields.items():
            if v is not None:
                buf.write(f"--{boundary}\r\nContent-Disposition: form-data; name=\"{k}\"\r\n\r\n{v}\r\n".encode())
        buf.write(f"--{boundary}\r\nContent-Disposition: form-data; name=\"artifact\"; filename=\"model.tar.gz\"\r\n"
                  "Content-Type: application/gzip\r\n\r\n".encode())
        buf.write(blob)
        buf.write(f"\r\n--{boundary}--\r\n".encode())
        return self._request("POST", f"/api/workspaces/{workspace}/models/{name}/versions", data=buf.getvalue(),
                             content_type=f"multipart/form-data; boundary={boundary}")

    def versions(self, workspace: str, name: str) -> list:
        return self._request("GET", f"/api/workspaces/{workspace}/models/{name}/versions")

    def promote(self, workspace: str, name: str, version: int, stage: str, *, reason: str | None = None,
                evidence: dict | None = None) -> dict:
        return self._request("POST", f"/api/workspaces/{workspace}/models/{name}/versions/{version}/transitions",
                             body={"stage": stage, "reason": reason, "evidence": evidence or {}})

    def pending_approvals(self, workspace: str) -> list:
        return self._request("GET", f"/api/workspaces/{workspace}/promotions?status=pending")

    def approve(self, request_id: str, note: str | None = None) -> dict:
        return self._request("POST", f"/api/promotions/{request_id}/approve", body={"note": note})

    def reject(self, request_id: str, note: str | None = None) -> dict:
        return self._request("POST", f"/api/promotions/{request_id}/reject", body={"note": note})

    def download(self, workspace: str, name: str, *, version: int | None = None, stage: str = "production",
                 dest=None) -> Path:
        """Download and safely extract a model version; returns its directory."""
        from .storage import sha256, untar_to
        if version is None:
            version = self._request("GET", f"/api/workspaces/{workspace}/models/{name}/resolve?stage={stage}")["version"]
        info = next(v for v in self.versions(workspace, name) if v["version"] == version)
        blob = self._request("GET", f"/api/workspaces/{workspace}/models/{name}/versions/{version}/artifact", raw=True)
        if sha256(blob) != info["artifact_sha256"]:
            raise HubError(0, "Downloaded artifact failed its checksum")
        dest = Path(dest or tempfile.mkdtemp(prefix=f"{name}-v{version}-"))
        return untar_to(blob, dest)

    def load_model(self, workspace: str, name: str, *, version: int | None = None, stage: str = "production"):
        from ..automl import load_model
        return load_model(self.download(workspace, name, version=version, stage=stage))

    def report_monitoring(self, workspace: str, name: str, report, version: int | None = None) -> dict:
        """Send a ``Monitor.check`` result to the Hub (``Monitor.on_check(lambda r: hub.report_monitoring(...))``)."""
        return self._request("POST", f"/api/workspaces/{workspace}/models/{name}/monitoring", body={
            "version": version, "rows": report.rows, "drift_share": report.data_drift.drift_share,
            "metric": (report.performance or {}).get("metric"),
            "metric_value": (report.performance or {}).get("current"),
            "alerts": [{"severity": a.severity, "kind": a.kind, "message": a.message} for a in report.alerts],
            "retrain_recommended": report.retrain_recommended})


def _context_tags() -> dict:
    """Where a run comes from: the notebook (inside a Hub kernel) and the git commit, when there is one."""
    tags = {}
    if os.environ.get("MLPILOT_NOTEBOOK_ID"):
        tags.update({"notebook_id": os.environ["MLPILOT_NOTEBOOK_ID"], "notebook": os.environ.get("MLPILOT_NOTEBOOK", "")})
    try:
        import subprocess
        def git(*a):
            return subprocess.run(["git", *a], capture_output=True, text=True, timeout=5, check=False).stdout.strip()
        commit = git("rev-parse", "HEAD")
        if commit:
            tags["git_commit"] = commit
            tags["git_dirty"] = "true" if git("status", "--porcelain", "--untracked-files=no") else "false"
            remote = git("config", "--get", "remote.origin.url")
            if remote and "@" not in remote:              # never record credentials embedded in a remote URL
                tags["git_remote"] = remote
    except Exception:  # noqa: BLE001 - no git, or not a repository
        pass
    tags.update(_env_tags())
    return tags


_ENV_PACKAGES = ("dataspoof-mlpilot", "numpy", "polars", "pandas", "scikit-learn", "lightgbm", "xgboost", "catboost", "torch", "keras",
                 "transformers", "duckdb", "pyarrow")


def _env_tags() -> dict:
    """The environment a run ran in: Python, the OS and the installed versions of the packages that change
    results, as ``env.*`` tags (compare shows which differ between two runs)."""
    import platform
    from importlib.metadata import PackageNotFoundError, version
    out = {"env.python": platform.python_version(), "env.platform": f"{platform.system()}-{platform.machine()}"}
    for pkg in _ENV_PACKAGES:
        try:
            out[f"env.{pkg}"] = version(pkg)
        except PackageNotFoundError:
            pass
    torch = sys.modules.get("torch")             # only when the run already imported it (importing torch is slow)
    cuda = getattr(getattr(torch, "version", None), "cuda", None)
    if cuda:
        out["env.cuda"] = str(cuda)
    return out


class _RunContext:
    def __init__(self, hub: HubClient, workspace: str, experiment: str, name: str, params, tags):
        self.hub, self.workspace, self.experiment, self.name = hub, workspace, experiment, name
        self.params, self.tags = params, tags
        self.info: dict = {}

    @property
    def id(self) -> str:
        return self.info["id"]

    def __enter__(self):
        self.info = self.hub.start_run(self.workspace, experiment=self.experiment, name=self.name, params=self.params, tags=self.tags)
        return self

    def log(self, *, params=None, metrics=None, tags=None, step: int | None = None):
        return self.hub.log(self.info, params=params, metrics=metrics, tags=tags, step=step)

    def artifact(self, name: str, content):
        return self.hub.log_artifact(self.info, name, content)

    def __exit__(self, exc_type, exc, tb):
        self.hub.end_run(self.info, "failed" if exc_type else "finished")
        return False
