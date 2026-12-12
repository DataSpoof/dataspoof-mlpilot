"""The MLPilot worker: runs a cluster's queued jobs and reports back to the Hub.

    mlpilot hub worker --url https://hub.example.com --workspace team --cluster train-gpu-cluster
    # token in AC_HUB_TOKEN (a service account's, with the data_scientist role)

It sends a heartbeat (hardware, CPU / GPU / memory use) every 30 seconds, claims the oldest queued job
of its cluster, runs it, streams progress, metrics and logs, honours pause and cancel, and finishes
it. What it runs, by job:

* **training** (``config.spec``): :func:`mlpilot.dl.train` on the job's dataset; epoch metrics go to
  the experiment run, the best checkpoint and the model are stored with the run, and with
  ``register_as`` the model becomes a new registry version;
* **batch** scoring (``config.dataset_id`` and a model version): predictions in batches, saved as a
  new dataset;
* **commands** (``config.command``, e.g. an ETL step): only on workers started with
  ``--allow-commands``, with the schedule's timeout.

``--backend kubernetes`` runs each claimed job as a Kubernetes Job instead (``mlpilot hub run-job``
in a pod, with the job's CPU / memory / GPU requests), applied with ``kubectl``.
"""

from __future__ import annotations

import json
import os
import platform
import shlex
import socket
import subprocess
import tempfile
import threading
import time
import traceback
from pathlib import Path

from .client import HubClient, HubError


class Cancelled(Exception):
    pass


def _wait_if_paused(client: HubClient, job_id: str, status: str) -> None:
    while status == "paused":
        time.sleep(2)
        status = client.job_progress(job_id)["status"]
    if status == "cancelled":
        raise Cancelled()


# ── the jobs ──────────────────────────────────────────────────────────────────
def run_training(client: HubClient, job: dict) -> dict:
    from ..dl import StopTraining, TrainSpec, train
    cfg = job["config"]
    jid, ws = job["id"], job["workspace"]
    spec = TrainSpec.from_dict(cfg["spec"])
    client.job_progress(jid, progress=0.0, log=[f"loading dataset {job.get('input')}"])
    df = client.dataset_by_id(cfg["dataset_id"])
    epochs = spec.config.epochs
    client.job_progress(jid, records_total=df.height, log=[f"{df.height:,} rows; training {spec.architecture} for up to {epochs} epochs on "
                                                          f"{spec.resources.device}"])

    run_id = cfg.get("run_id")
    every = int(cfg.get("checkpoint_every", 1))
    ckdir = Path(tempfile.mkdtemp(prefix="mlpilot-train-")) / "ckpt"
    ckdir.mkdir(parents=True)
    resume = False
    if run_id and int(cfg.get("attempts", 1)) > 1:                 # a retry: continue from the last uploaded checkpoint
        for name in ("last.pt", "best.pt"):
            blob = client.download_artifact(run_id, f"checkpoints/{name}")
            if blob:
                (ckdir / name).write_bytes(blob)
        resume = (ckdir / "last.pt").exists()
        client.job_progress(jid, log=["resuming from the last checkpoint" if resume else "no checkpoint to resume from: starting over"])

    def on_epoch(row: dict):
        if run_id and every and (row["epoch"] + 1) % every == 0 and (ckdir / "last.pt").exists():
            client.log_artifact(run_id, "checkpoints/last.pt", (ckdir / "last.pt").read_bytes())
            if (ckdir / "best.pt").exists():
                client.log_artifact(run_id, "checkpoints/best.pt", (ckdir / "best.pt").read_bytes())
        msg = ", ".join(f"{k}={v:.4g}" for k, v in row.items() if k in ("train_loss", "val_loss", "val_accuracy", "val_auc", "val_rmse", "val_r2"))
        st = client.job_progress(jid, progress=min(0.99, (row["epoch"] + 1) / epochs), step=row["epoch"], metrics=row,
                                 records_done=df.height, log=[f"epoch {row['epoch'] + 1}/{epochs}: {msg}"])["status"]
        try:
            _wait_if_paused(client, jid, st)
        except Cancelled:
            raise StopTraining() from None

    try:
        res = train(df, spec, checkpoint_dir=ckdir, resume=resume, callbacks=[on_epoch])
        if client.job(jid)["status"] == "cancelled":
            raise Cancelled()
        out = None
        if res.events:
            client.job_progress(jid, log=[f"epoch {e.get('epoch')}: {e['event']}" for e in res.events][-50:])
        if run_id:
            best = ckdir / "best.pt"
            if best.exists():
                client.log_artifact(run_id, "checkpoints/best.pt", best.read_bytes())
            client.log_artifact(run_id, "train_manifest.json", json.dumps(res.manifest, indent=2, default=str))
            client.log_artifact(run_id, "history.json", json.dumps(res.history, indent=1, default=str))
        if cfg.get("register_as"):
            v = client.register(ws, cfg["register_as"], res.model, run_id=run_id, metrics=res.metrics,
                                description=f"{res.model.architecture} trained by job {job['name']}")
            out = f"model:{cfg['register_as']}:v{v['version']}"
            client.job_progress(jid, log=[f"registered {cfg['register_as']} v{v['version']}"])
    finally:
        import shutil
        shutil.rmtree(ckdir.parent, ignore_errors=True)
    return {"metrics": res.metrics, "manifest": {**res.manifest, "best_epoch": res.best_epoch}, "output_uri": out}


def run_automl(client: HubClient, job: dict) -> dict:
    """Re-fit an AutoML model on a dataset (e.g. newer data after drift) and register it as a new version."""
    import time as _t

    from ..automl import AutoML
    cfg, jid, ws = job["config"], job["id"], job["workspace"]
    df = client.dataset_by_id(cfg["dataset_id"])
    target = cfg["target"]
    client.job_progress(jid, progress=0.05, records_total=df.height, log=[f"{df.height:,} rows; AutoML on {target!r} "
                                                                          f"({', '.join(cfg.get('include') or ['all algorithms'])})"])
    n = df.height
    cut = int(n * 0.8)
    shuffled = df.sample(fraction=1.0, shuffle=True, seed=int(cfg.get("seed", 0)))
    train_df, hold = shuffled[:cut], shuffled[cut:]
    t0 = _t.time()
    model = AutoML(target, time_budget=float(cfg.get("time_budget", 60)), include=cfg.get("include") or None, verbose=False).fit(train_df)
    metrics = {k: float(v) for k, v in model.evaluate(hold).items() if isinstance(v, (int, float))}
    client.job_progress(jid, progress=0.9, step=0, metrics=metrics, log=[f"fitted in {_t.time() - t0:.0f}s: " +
                                                                         ", ".join(f"{k}={v:.4g}" for k, v in list(metrics.items())[:4])])
    v = client.register(ws, cfg["model_name"], model, run_id=cfg.get("run_id"), metrics=metrics,
                        description=cfg.get("description") or f"Retrained by job {job['name']}")
    client.job_progress(jid, log=[f"registered {cfg['model_name']} v{v['version']}"])
    return {"metrics": metrics, "output_uri": f"model:{cfg['model_name']}:v{v['version']}", "manifest": {"rows": n, "holdout": n - cut}}


def run_batch(client: HubClient, job: dict) -> dict:
    from ..deploy.scoring import score
    cfg, jid, ws = job["config"], job["id"], job["workspace"]
    model = client.load_model(ws, job["model_name"], version=job["model_version"])
    df = client.dataset_by_id(cfg["dataset_id"])
    bs = int(cfg.get("batch_size") or 10_000)
    keep = [c for c in cfg.get("keep") or [] if c in df.columns] or None
    parts = []
    for i in range(0, df.height, bs):
        parts.append(score(model, df.slice(i, bs), keep=keep))
        st = client.job_progress(jid, progress=min(0.99, (i + bs) / max(1, df.height)), records_done=min(df.height, i + bs),
                                 records_total=df.height)["status"]
        _wait_if_paused(client, jid, st)
    import polars as pl
    out = pl.concat(parts, how="diagonal_relaxed") if parts else pl.DataFrame()
    name = cfg.get("output_name") or f"{job['name']}-predictions"
    d = client.upload_dataset(ws, name, out)
    return {"output_uri": f"dataset:{name}:v{d['version']}", "metrics": {"rows": out.height}}


def run_command(client: HubClient, job: dict, *, allow: bool) -> dict:
    cfg, jid = job["config"], job["id"]
    cmd = cfg.get("command")
    if not cmd:
        raise RuntimeError(f"{job['kind']} job {job['name']!r} has no command, and this worker has no built-in runner for it")
    if not allow:
        raise RuntimeError("This worker doesn't run commands; start it with --allow-commands")
    argv = cmd if isinstance(cmd, list) else shlex.split(cmd)
    timeout = 60 * float(cfg.get("timeout_minutes") or 120)
    t0 = time.time()
    p = subprocess.Popen(argv, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, cwd=cfg.get("cwd") or None)
    buf: list[str] = []
    last = time.time()
    assert p.stdout is not None
    for line in p.stdout:
        buf.append(line.rstrip())
        if time.time() - last > 2 or len(buf) > 50:
            st = client.job_progress(jid, log=buf[-200:])["status"]
            buf, last = [], time.time()
            if st == "cancelled":
                p.kill()
                raise Cancelled()
        if time.time() - t0 > timeout:
            p.kill()
            raise TimeoutError(f"the command ran over its {timeout / 60:.0f}-minute timeout")
    p.wait()
    if buf:
        client.job_progress(jid, log=buf[-200:])
    if p.returncode:
        raise RuntimeError(f"the command exited with {p.returncode}")
    return {"metrics": {"seconds": round(time.time() - t0, 1)}}


def run_job(client: HubClient, job: dict, *, allow_commands: bool = False) -> str:
    """Run one claimed job to the end and report it; returns its final status."""
    jid = job["id"]
    try:
        if job["kind"] == "training" and job["config"].get("spec") is not None:
            out = run_training(client, job)
        elif job["kind"] == "batch" and job["config"].get("dataset_id") and job.get("model_name"):
            out = run_batch(client, job)
        elif job["kind"] in ("automl", "training") and job["config"].get("target") and job["config"].get("dataset_id"):
            out = run_automl(client, job)
        else:
            out = run_command(client, job, allow=allow_commands)
        client.job_finish(jid, "completed", **out)
        return "completed"
    except Cancelled:
        return "cancelled"
    except Exception as exc:  # noqa: BLE001 - report every failure on the job
        detail = f"{type(exc).__name__}: {exc}\n{traceback.format_exc(limit=4)}"
        try:
            client.job_finish(jid, "failed", error=detail[:20_000])
        except HubError:
            pass
        return "failed"


# ── the agent ─────────────────────────────────────────────────────────────────
def _usage() -> list[dict]:
    pts = []
    try:
        import psutil
        pts += [{"name": "cpu_pct", "value": psutil.cpu_percent(interval=0.2)}, {"name": "mem_pct", "value": psutil.virtual_memory().percent},
                {"name": "disk_pct", "value": psutil.disk_usage(os.path.abspath(os.sep)).percent}]
    except ImportError:
        pass
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=utilization.gpu", "--format=csv,noheader,nounits"], capture_output=True,
                             text=True, timeout=5, check=True).stdout.split()
        if out:
            pts.append({"name": "gpu_pct", "value": sum(float(x) for x in out) / len(out)})
    except Exception:  # noqa: BLE001 - no NVIDIA GPU
        pass
    return pts


def _devices() -> list:
    try:
        from ..dl.devices import list_devices
        return list_devices()
    except Exception:  # noqa: BLE001
        return [{"device": "cpu", "kind": "cpu", "name": platform.processor() or "CPU"}]


def k8s_manifest(job: dict, *, image: str, namespace: str, token_secret: str, hub_url: str, service_account: str | None = None) -> dict:
    """A Kubernetes Job that runs one claimed MLPilot job (``mlpilot hub run-job``) with its resource requests."""
    spec = (job["config"].get("spec") or {})
    res = spec.get("resources") or {}
    gpus = int(res.get("gpus", 0) or 0) if str(res.get("device", "auto")) not in ("cpu",) else 0
    limits: dict = {"cpu": str(job["config"].get("cpu", 4)), "memory": f"{job['config'].get('memory_gb', 16)}Gi"}
    if gpus:
        limits["nvidia.com/gpu"] = str(gpus)
    name = f"mlpilot-{job['id'][:12]}"
    pod: dict = {"restartPolicy": "Never", "containers": [{
        "name": "job", "image": image, "args": ["mlpilot", "hub", "run-job", job["id"]],
        "env": [{"name": "AC_HUB_URL", "value": hub_url},
                {"name": "AC_HUB_TOKEN", "valueFrom": {"secretKeyRef": {"name": token_secret, "key": "token"}}}],
        "resources": {"requests": dict(limits), "limits": dict(limits)},
        "securityContext": {"runAsNonRoot": True, "allowPrivilegeEscalation": False, "readOnlyRootFilesystem": False,
                            "capabilities": {"drop": ["ALL"]}}}]}
    if gpus:
        pod["tolerations"] = [{"key": "nvidia.com/gpu", "operator": "Exists", "effect": "NoSchedule"}]
    if service_account:
        pod["serviceAccountName"] = service_account
    return {"apiVersion": "batch/v1", "kind": "Job",
            "metadata": {"name": name, "namespace": namespace, "labels": {"app.kubernetes.io/name": "mlpilot-job", "mlpilot/job-id": job["id"]}},
            "spec": {"backoffLimit": 0, "ttlSecondsAfterFinished": 86_400, "activeDeadlineSeconds": int(60 * float(job["config"].get("timeout_minutes") or 24 * 60)),
                     "template": {"metadata": {"labels": {"mlpilot/job-id": job["id"]}}, "spec": pod}}}


class Worker:
    def __init__(self, client: HubClient, workspace: str, cluster: str, *, name: str | None = None, backend: str = "process",
                 allow_commands: bool = False, poll: float = 5.0, image: str | None = None, namespace: str = "default",
                 token_secret: str = "mlpilot-worker-token", kubectl: str = "kubectl", kinds=None):
        self.client, self.workspace = client, workspace
        self.cluster_id = self._resolve(cluster)
        self.name = name or f"{socket.gethostname()}-{os.getpid()}"
        self.backend, self.allow_commands, self.poll = backend, allow_commands, poll
        self.image, self.namespace, self.token_secret, self.kubectl = image, namespace, token_secret, kubectl
        self.kinds = kinds
        self._stop = threading.Event()

    def _resolve(self, cluster: str) -> str:
        for c in self.client.clusters(self.workspace):
            if cluster in (c["id"], c["name"]):
                return c["id"]
        raise ValueError(f"No cluster {cluster!r} in {self.workspace}")

    def beat(self):
        from importlib import metadata
        try:
            version = metadata.version("dataspoof-mlpilot")
        except metadata.PackageNotFoundError:
            version = None
        self.client.heartbeat(self.cluster_id, self.name, devices=_devices(), version=version, backend=self.backend)
        pts = _usage()
        if pts:
            self.client.cluster_metrics(self.cluster_id, pts)

    def _beats(self):
        while not self._stop.wait(30):
            try:
                self.beat()
            except Exception:  # noqa: BLE001 - keep beating through Hub restarts
                pass

    def once(self) -> str | None:
        """Claim and run one job; returns its final status (None when nothing was queued)."""
        job = self.client.claim(self.cluster_id, self.name, self.kinds)
        if not job:
            return None
        if self.backend == "kubernetes":
            return self.submit_k8s(job)
        return run_job(self.client, job, allow_commands=self.allow_commands)

    def submit_k8s(self, job: dict) -> str:
        if not self.image:
            raise ValueError("--backend kubernetes needs --image (an image with mlpilot installed)")
        man = k8s_manifest(job, image=self.image, namespace=self.namespace, token_secret=self.token_secret, hub_url=self.client.url)
        p = subprocess.run([self.kubectl, "apply", "-f", "-"], input=json.dumps(man), capture_output=True, text=True, timeout=60)
        if p.returncode:
            self.client.job_finish(job["id"], "failed", error=f"kubectl apply failed: {p.stderr.strip()[:2000]}")
            return "failed"
        self.client.job_progress(job["id"], log=[f"submitted Kubernetes Job {man['metadata']['name']} in {self.namespace}"])
        return "submitted"

    def run_forever(self, *, max_jobs: int | None = None):
        self.beat()
        threading.Thread(target=self._beats, daemon=True, name="mlpilot-heartbeat").start()
        done = 0
        while not self._stop.is_set():
            try:
                status = self.once()
            except HubError as exc:
                status = None
                print(f"[mlpilot worker] Hub error: {exc}", flush=True)
            if status is None:
                self._stop.wait(self.poll)
                continue
            done += 1
            print(f"[mlpilot worker] job {status}", flush=True)
            if max_jobs and done >= max_jobs:
                break

    def stop(self):
        self._stop.set()


def run_one(job_id: str, *, allow_commands: bool = False) -> str:
    """Inside a Kubernetes pod: run a job that a worker already claimed (``mlpilot hub run-job``)."""
    client = HubClient()
    return run_job(client, client._request("GET", f"/api/compute/jobs/{job_id}/claimed"), allow_commands=allow_commands)
