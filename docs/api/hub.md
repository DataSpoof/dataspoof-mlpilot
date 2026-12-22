# Hub (platform server): API reference

Generated from the source docstrings. For a task-oriented introduction, read the [Hub (platform server) guide](../guide/hub.md).

**On this page:**

- [`mlpilot.hub`](#mlpilothub)
- [`mlpilot.hub.app`](#mlpilothubapp): `WorkspaceIn`, `OrgIn`, `QuotaIn`, `OrgUserIn`, `MemberIn`, `TokenIn`, `ServiceAccountIn`, `RunIn`, `RunUpdate`, `TransitionIn`, `DecisionIn`, `MonitorIn`, `create_app`, `bootstrap_admin`
- [`mlpilot.hub.client`](#mlpilothubclient): `HubError`, `HubClient`
- [`mlpilot.hub.db`](#mlpilothubdb): `utcnow`, `new_id`, `Base`, `Organization`, `Usage`, `Workspace`, `User`, `Membership`, `ApiToken`, `Run`, `ModelVersion`, `PromotionRequest`, `MonitorResult`, `AuditEntry` …
- [`mlpilot.hub.demo`](#mlpilothubdemo): `churn_frame`, `with_issues`, `claims_frame`, `binary_metrics`, `seed_demo`, `demo_project`
- [`mlpilot.hub.kernels`](#mlpilothubkernels): `enabled`, `Execution`, `KernelSession`, `KernelPool`
- [`mlpilot.hub.platform`](#mlpilothubplatform): `ProjectIn`, `ProjectUpdate`, `StudioIn`, `StudioSave`, `WorkflowIn`, `DatasetProjectIn`, `PlanIn`, `AutopilotIn`, `ApproveStepIn`, `DeploymentIn`, `PolicyIn`, `RiskIn`, `add_platform_routes`
- [`mlpilot.hub.policy`](#mlpilothubpolicy): `PolicyUnavailable`, `OPAPolicy`
- [`mlpilot.hub.security`](#mlpilothubsecurity): `AuthError`, `hash_token`, `create_token`, `user_from_api_token`, `OIDCVerifier`, `user_from_claims`, `role_in`, `require_role`, `audit`, `verify_audit_chain`
- [`mlpilot.hub.storage`](#mlpilothubstorage): `tar_directory`, `untar_to`, `sha256`, `ArtifactStore`
- [`mlpilot.hub.worker`](#mlpilothubworker): `Cancelled`, `run_training`, `run_automl`, `run_batch`, `run_command`, `run_job`, `k8s_manifest`, `Worker`, `run_one`

---

## `mlpilot.hub`

<sub>Source: [`mlpilot/hub/__init__.py`](https://github.com/DataSpoof/dataspoof-mlpilot/blob/main/mlpilot/hub/__init__.py)</sub>

MLPilot Hub: the multi-user platform (server + client).

* `create_app()`     FastAPI server: workspaces, RBAC (viewer / data_scientist / approver / admin),
  SSO via OIDC + API tokens, runs, model registry with artifact storage
  (disk / S3 / GCS / Azure), four-eyes production approvals with policy gates,
  monitoring results, a hash-chained audit log, and a web UI.
* `HubClient`        Python client (standard library only).
* CLI: `mlpilot hub serve | create-admin`.

The server needs `pip install "dataspoof-mlpilot[server]"`; the client needs nothing extra.

---

## `mlpilot.hub.app`

<sub>Source: [`mlpilot/hub/app.py`](https://github.com/DataSpoof/dataspoof-mlpilot/blob/main/mlpilot/hub/app.py)</sub>

MLPilot Hub: the multi-user platform server (FastAPI).

Run: `mlpilot hub serve` (or `uvicorn mlpilot.hub.app:app`). Configuration
(environment variables):

* `AC_HUB_DATABASE_URL`   `postgresql+psycopg://…` in production (default: SQLite file `hub.db`)
* `AC_HUB_ARTIFACTS`      artifact root: a directory or `s3://` / `gs://` / `az://` URL
* `AC_OIDC_ISSUER` / `AC_OIDC_AUDIENCE` / `AC_OIDC_JWKS_URL`   single sign-on (OIDC)
* `AC_HUB_GROUP_ROLES`    JSON: identity-provider group -> ["workspace", "role"]
* `AC_HUB_MAX_ARTIFACT_MB` upload limit (default 500)
* `AC_MODEL_PUBLIC_KEY`   if set, uploaded models must carry a valid signature
* `AC_HUB_OPA_URL`        Open Policy Agent for access and promotion decisions (see hub.policy)

Any of these may be a secret reference (`vault://secret/hub#database_url`, `aws-sm://...`,
`file:///run/secrets/...`) instead of the value; see `mlpilot.secretstore`.

API: `/api/...` (OpenAPI docs at `/docs`); web UI at `/`.

### class `WorkspaceIn`

```python
class WorkspaceIn(BaseModel):
```

### class `OrgIn`

```python
class OrgIn(BaseModel):
```

### class `QuotaIn`

```python
class QuotaIn(BaseModel):
```

### class `OrgUserIn`

```python
class OrgUserIn(BaseModel):
```

### class `MemberIn`

```python
class MemberIn(BaseModel):
```

### class `TokenIn`

```python
class TokenIn(BaseModel):
```

### class `ServiceAccountIn`

```python
class ServiceAccountIn(BaseModel):
```

### class `RunIn`

```python
class RunIn(BaseModel):
```

### class `RunUpdate`

```python
class RunUpdate(BaseModel):
```

### class `TransitionIn`

```python
class TransitionIn(BaseModel):
```

### class `DecisionIn`

```python
class DecisionIn(BaseModel):
```

### class `MonitorIn`

```python
class MonitorIn(BaseModel):
```

### `create_app()`

```python
def create_app(*, database_url: str | None=None, artifact_root: str | None=None, oidc=None, group_roles: dict | None=None, max_artifact_mb: int | None=None, opa=None) -> FastAPI
```

`opa`: an `OPAPolicy` (default: from `AC_HUB_OPA_URL`).

### `bootstrap_admin()`

```python
def bootstrap_admin(database_url: str | None=None, name: str='admin', email: str | None=None) -> str
```

Create a platform admin (if missing) and return a new API token for it (printed once).

---

## `mlpilot.hub.client`

<sub>Source: [`mlpilot/hub/client.py`](https://github.com/DataSpoof/dataspoof-mlpilot/blob/main/mlpilot/hub/client.py)</sub>

Python client for the Hub (standard library only).

```python
hub = HubClient("https://hub.example.com", token=os.environ["AC_HUB_TOKEN"])
run = hub.start_run("churn", experiment="weekly", name="automl")
hub.log(run, params={"time_budget": 60}, metrics={"test_roc_auc": 0.91})
v = hub.register("churn", "churn-model", model, run_id=run["id"], metrics={"test_roc_auc": 0.91})
hub.promote("churn", "churn-model", v["version"], "production", reason="beats v3")  # -> pending approval
model = hub.load_model("churn", "churn-model", stage="production")
```

Inside a Hub notebook, `HubClient()` needs no arguments (the kernel is signed in as you), and

```python
df = hub.dataset("churn", "transactions")            # newest version as a Polars frame
hub.sql("churn", "select segment, avg(amount) from transactions group by 1")
with hub.run("churn", experiment="weekly", name="xgb", params={"depth": 6}) as run:
    run.log(metrics={"auc": 0.91}, step=1)            # metric history per step
    run.artifact("model-card.md", text)               # stored with the run
```

Runs record the notebook they came from and, when the code is in a git repository, its commit.

### class `HubError`

```python
class HubError(Exception):
```

**Constructor**

```python
HubError(status: int, detail)
```

### class `HubClient`

```python
class HubClient:
```

**Constructor**

```python
HubClient(url: str | None=None, token: str | None=None, *, timeout: float=60.0)
```

#### `HubClient.me()`

```python
me() -> dict
```

#### `HubClient.start_run()`

```python
start_run(workspace: str, *, experiment: str, name: str, params: dict | None=None, tags: dict | None=None) -> dict
```

#### `HubClient.log()`

```python
log(run, *, params=None, metrics=None, tags=None, datasets=None, status=None, step: int | None=None) -> dict
```

Update a run. With `step`, the metrics are also appended to the run's metric history.

#### `HubClient.log_artifact()`

```python
log_artifact(run, name: str, content) -> dict
```

Store a file with a run (bytes, text, or a path).

#### `HubClient.artifacts()`

```python
artifacts(run) -> list
```

#### `HubClient.download_artifact()`

```python
download_artifact(run, name: str) -> bytes | None
```

The bytes of a run's artifact by name (None when the run has none by that name).

#### `HubClient.run()`

```python
run(workspace: str, *, experiment: str | None=None, name: str='run', params: dict | None=None, tags: dict | None=None)
```

A run as a context manager: finished on success, `failed` when the block raises.

#### `HubClient.datasets()`

```python
datasets(workspace: str) -> list
```

#### `HubClient.dataset()`

```python
dataset(workspace: str, name: str, *, version: int | None=None)
```

A dataset version as a Polars DataFrame (the newest one unless `version` is given).

#### `HubClient.dataset_by_id()`

```python
dataset_by_id(dataset_id: str)
```

#### `HubClient.upload_dataset()`

```python
upload_dataset(workspace: str, name: str, df) -> dict
```

Store a Polars / pandas frame as a new version of dataset `name`.

#### `HubClient.submit_training()`

```python
submit_training(workspace: str, *, name: str, dataset_id: str, target: str, spec: dict | None=None, cluster_id: str | None=None, experiment: str='training', register_as: str | None=None) -> dict
```

#### `HubClient.claim()`

```python
claim(cluster_id: str, worker: str, kinds=None)
```

#### `HubClient.job_progress()`

```python
job_progress(job_id: str, **fields) -> dict
```

#### `HubClient.job_finish()`

```python
job_finish(job_id: str, status: str, **fields) -> dict
```

#### `HubClient.job()`

```python
job(job_id: str) -> dict
```

#### `HubClient.heartbeat()`

```python
heartbeat(cluster_id: str, worker: str, *, devices=None, version=None, backend='process') -> dict
```

#### `HubClient.cluster_metrics()`

```python
cluster_metrics(cluster_id: str, points: list) -> dict
```

#### `HubClient.clusters()`

```python
clusters(workspace: str) -> list
```

#### `HubClient.sql()`

```python
sql(workspace: str, query: str, *, limit: int=10000)
```

Run SQL over the workspace's datasets (each is a table named after the dataset).

#### `HubClient.end_run()`

```python
end_run(run, status: str='finished') -> dict
```

#### `HubClient.register()`

```python
register(workspace: str, name: str, model, *, run_id: str | None=None, metrics: dict | None=None, description: str | None=None) -> dict
```

Upload a fitted model (or a saved model directory) as a new version (stage `dev`).

#### `HubClient.versions()`

```python
versions(workspace: str, name: str) -> list
```

#### `HubClient.promote()`

```python
promote(workspace: str, name: str, version: int, stage: str, *, reason: str | None=None, evidence: dict | None=None) -> dict
```

#### `HubClient.pending_approvals()`

```python
pending_approvals(workspace: str) -> list
```

#### `HubClient.approve()`

```python
approve(request_id: str, note: str | None=None) -> dict
```

#### `HubClient.reject()`

```python
reject(request_id: str, note: str | None=None) -> dict
```

#### `HubClient.download()`

```python
download(workspace: str, name: str, *, version: int | None=None, stage: str='production', dest=None) -> Path
```

Download and safely extract a model version; returns its directory.

#### `HubClient.load_model()`

```python
load_model(workspace: str, name: str, *, version: int | None=None, stage: str='production')
```

#### `HubClient.report_monitoring()`

```python
report_monitoring(workspace: str, name: str, report, version: int | None=None) -> dict
```

Send a `Monitor.check` result to the Hub (`Monitor.on_check(lambda r: hub.report_monitoring(...))`).

---

## `mlpilot.hub.db`

<sub>Source: [`mlpilot/hub/db.py`](https://github.com/DataSpoof/dataspoof-mlpilot/blob/main/mlpilot/hub/db.py)</sub>

Hub metadata database (SQLAlchemy 2.0): PostgreSQL in production, SQLite for development.

### `utcnow()`

```python
def utcnow() -> _dt.datetime
```

### `new_id()`

```python
def new_id() -> str
```

### class `Base`

```python
class Base(DeclarativeBase):
```

### class `Organization`

```python
class Organization(Base):
```

A tenant: owns workspaces and users; quotas bound what it may use.

### class `Usage`

```python
class Usage(Base):
```

Metered usage per organisation and day (api_calls, runs, model_versions, storage_bytes).

### class `Workspace`

```python
class Workspace(Base):
```

### class `User`

```python
class User(Base):
```

### class `Membership`

```python
class Membership(Base):
```

### class `ApiToken`

```python
class ApiToken(Base):
```

### class `Run`

```python
class Run(Base):
```

### class `ModelVersion`

```python
class ModelVersion(Base):
```

### class `PromotionRequest`

```python
class PromotionRequest(Base):
```

### class `MonitorResult`

```python
class MonitorResult(Base):
```

### class `AuditEntry`

```python
class AuditEntry(Base):
```

### class `Project`

```python
class Project(Base):
```

### class `Dataset`

```python
class Dataset(Base):
```

### class `Workflow`

```python
class Workflow(Base):
```

### class `AutopilotRun`

```python
class AutopilotRun(Base):
```

### class `Deployment`

```python
class Deployment(Base):
```

### class `ComputeCluster`

```python
class ComputeCluster(Base):
```

A compute pool jobs run on (local machine, Dask / Ray / Spark cluster, or a Kubernetes node pool).

### class `ComputeJob`

```python
class ComputeJob(Base):
```

Any job on compute: training, batch inference, ETL, AutoML. Batch jobs submitted through the
console really run (scoring a registered model over a dataset) and report progress here.

### class `MetricPoint`

```python
class MetricPoint(Base):
```

Time series pushed by clusters, model servers and pipelines (`entity` e.g. `cluster:<id>`,
`deployment:<id>`, `lake`; `name` e.g. `cpu_pct`, `requests`, `latency_p95_ms`).

### class `RequestLog`

```python
class RequestLog(Base):
```

Individual inference requests a model server reports (status, latency, prediction, confidence).

### class `Connector`

```python
class Connector(Base):
```

A data source the lake ingests from. `config` holds non-secret settings; credentials are
secret references (`vault://`, `aws-sm://`, `env://`), never values.

### class `Alert`

```python
class Alert(Base):
```

### class `Incident`

```python
class Incident(Base):
```

### class `DriftReportRow`

```python
class DriftReportRow(Base):
```

A drift comparison computed by `mlpilot.monitoring.drift_report` (reference vs current).

### class `AbTest`

```python
class AbTest(Base):
```

### class `AbObservation`

```python
class AbObservation(Base):
```

One reporting window of an A/B test variant: request count and the metric values measured on it.

### class `JobSchedule`

```python
class JobSchedule(Base):
```

A recurring (cron) or one-time job. Schedules with a batch configuration really run in the Hub
(`config.batch`); others dispatch a queued ComputeJob for the cluster's worker to pick up.

### class `ContainerImage`

```python
class ContainerImage(Base):
```

A container image jobs and deployments run in. Registries push builds, pulls and scan results
to the Hub (`/api/images/...`); a scan can also run in the Hub with Trivy when it is installed.

### class `PythonEnv`

```python
class PythonEnv(Base):
```

A pinned Python environment (packages and versions) jobs and images are built from.

### class `Notebook`

```python
class Notebook(Base):
```

A notebook in the Data Science Workspace, stored as nbformat 4 JSON (exports as .ipynb).

### class `BusinessCase`

```python
class BusinessCase(Base):
```

What a model's decisions are worth: value of a true positive, cost of a false positive / negative,
volume. Turns model metrics into money per day and retraining into a break-even decision.

### class `RunMetric`

```python
class RunMetric(Base):
```

One point of a run's metric history (loss per epoch, AUC per step ...).

### class `RunArtifact`

```python
class RunArtifact(Base):
```

A file stored with a run (checkpoints, plots, model cards, configs).

### class `BIModel`

```python
class BIModel(Base):
```

AutoBI's semantic layer for one dataset: corrections to inferred column roles, the currency, the KPI
definitions everyone shares, and row filters applied to every query (set by admins).

### class `BIDashboard`

```python
class BIDashboard(Base):
```

An AutoBI dashboard: its spec (KPI cards, chart tiles, filters, alert rules), sharing, and saved versions.

### class `BIFolder`

```python
class BIFolder(Base):
```

### class `BIReport`

```python
class BIReport(Base):
```

An AutoBI report: generated from a template, a prompt or a dashboard; optionally on a schedule.

### `make_engine()`

```python
def make_engine(url: str)
```

### `init_db()`

```python
def init_db(url: str)
```

Create tables (idempotent), add columns introduced since the database was created, and
return a session factory.

---

## `mlpilot.hub.demo`

<sub>Source: [`mlpilot/hub/demo.py`](https://github.com/DataSpoof/dataspoof-mlpilot/blob/main/mlpilot/hub/demo.py)</sub>

`mlpilot hub demo`: a demo workspace that shows every console screen with data.

What is real: the datasets are uploaded through the API; the models are trained with MLPilot AutoML
and registered with their real holdout metrics, ROC curves and feature importance; promotion to
production goes through the two-person approval; deployments pass the Deploy Model checks (artifact
checksum, model load, health check, Docker context, policy); the request log holds real predictions;
drift reports are computed by MLPilot on daily batches; a batch job really scores a dataset; the A/B
test's windows are bootstrap samples of the two versions' real holdout predictions; incident root
causes come from the drift evidence.

What is simulated (there is no live traffic in a demo): the time series of request counts, latency,
error rates, uptime and cluster utilization, lake activity counts, the remote cluster records (only
the `local` cluster is this machine), and the history of earlier jobs and incidents. The workspace's
audit log records exactly that (`demo.seeded`).

### `churn_frame()`

```python
def churn_frame(n: int, seed: int, *, drift: float=0.0) -> pl.DataFrame
```

Customers with a learnable churn label; `drift` shifts amounts, ages and logins like a new population.

### `with_issues()`

```python
def with_issues(df: pl.DataFrame, seed: int, *, nulls: float=0.02, dupes: float=0.01) -> pl.DataFrame
```

Inject the problems real tables have: missing values, duplicated rows, negative amounts.

### `claims_frame()`

```python
def claims_frame(n: int, seed: int) -> pl.DataFrame
```

### `binary_metrics()`

```python
def binary_metrics(model, holdout) -> dict
```

Holdout metrics with precision / recall / F1 of the positive class for binary classifiers.

### `seed_demo()`

```python
def seed_demo(database_url: str | None=None, artifact_root: str | None=None, *, workspace: str='demo', rows: int=6000, train_budget: float=8.0, log=print, own_workspace: str | None='my-workspace') -> dict
```

Build the demo workspace; returns `{"token": <admin API token>, "workspace": ...}` (token shown once).

The demo workspace is marked as sample data: the console never opens it unless you switch to it. An empty
`own_workspace` (default `my-workspace`) is created for your own work and opened by default.

### `demo_project()`

```python
def demo_project(job_name: str, projects: dict) -> str | None
```

The demo project a simulated job belongs to, from its name (notebook sessions stay unattributed).

---

## `mlpilot.hub.kernels`

<sub>Source: [`mlpilot/hub/kernels.py`](https://github.com/DataSpoof/dataspoof-mlpilot/blob/main/mlpilot/hub/kernels.py)</sub>

Jupyter kernels for the Data Science Workspace (notebooks and the Python console).

Each notebook (and each user's console) gets its own IPython kernel process, started with the
Hub's interpreter so `import mlpilot` works, in a per-workspace working directory. The kernel's
environment carries `AC_HUB_URL`, `AC_HUB_TOKEN` (a short-lived token of the user, revoked
when the kernel stops) and `AC_HUB_WORKSPACE`, so `mlpilot.hub.client.HubClient()` inside a
notebook logs runs, registers models and reads datasets as that user, with that user's role.

Running code on the Hub machine is a deliberate choice of the operator: kernels start only when
the Hub runs with `AC_HUB_NOTEBOOKS=1` (`AC_HUB_MAX_KERNELS`, `AC_HUB_KERNELS_PER_USER` and
`AC_HUB_KERNEL_IDLE` seconds bound them).

Each kernel is held to its own folder (`AC_HUB_KERNEL_SANDBOX`, see `mlpilot.hub.sandbox`):

| Value | What a kernel can reach |
|---|---|
| `auto` (default) | `bwrap` where bubblewrap is installed (Linux), else `guard` |
| `bwrap` | A bubblewrap sandbox: its own folder (read-write), Python and system libraries (read-only), a private `/tmp` and process list. Enforced by the operating system. Shell tools work, inside the same walls. |
| `guard` | A guard in the kernel and every Python process it starts: no files outside its folder, no other programs, no other processes' environments. Stops ordinary code; native code (ctypes, compiled extensions) can get around it. |
| `off` | Everything the Hub's account can read. Only for a Hub used by one trusted person. |

`AC_HUB_KERNEL_READ_PATHS` (separated by `os.pathsep`) adds folders kernels may read, such as a shared data
drive. Notebooks read workspace data through the Hub (`HubClient`), with the user's role. For a hard boundary
on Windows, run the Hub on Linux with bubblewrap (`apt install bubblewrap`) or in a container.

### Serving deployments from the Hub

Every live deployment answers on the Hub at its endpoint, `/v1/predict/<deployment name>`:

| Request | Answer |
|---|---|
| `GET /v1/predict/<name>` | the model and version served, its input columns and an example request |
| `POST /v1/predict/<name>` with `{"records": [{...}]}` (or `{"instances": [...]}`, a list, one record) | `predictions`, `probabilities` for classifiers, `variant`, `latency_ms`, `warnings` for values that don't fit the schema |

Send a Hub token as `Authorization: Bearer <token>` or `X-API-Key: <token>`; the caller needs the viewer
role in the deployment's workspace. A canary gets its traffic share, a shadow scores a copy of each request
without answering, a paused deployment answers 503 and a stopped one 404 (saying when it was stopped). If
the same name is deployed in several workspaces, add `?workspace=<name>`. At most 10,000 records per request.
Each call is recorded on the deployment (requests, latency, the request log). For dedicated serving at
scale, run `mlpilot serve` or the generated Docker image instead.

### `enabled()`

```python
def enabled() -> bool
```

### class `Execution`

```python
class Execution:
```

**Constructor**

```python
Execution(code: str)
```

#### `Execution.to_dict()`

```python
to_dict() -> dict
```

### class `KernelSession`

```python
class KernelSession:
```

**Constructor**

```python
KernelSession(owner_id: str, workspace: str, key: str, env: dict, cwd: Path, on_close=None, startup: str | None=None)
```

#### `KernelSession.state` *(property)*

```python
state: str
```

#### `KernelSession.submit()`

```python
submit(code: str) -> Execution
```

#### `KernelSession.interrupt()`

```python
interrupt()
```

#### `KernelSession.restart()`

```python
restart()
```

#### `KernelSession.complete()`

```python
complete(code: str, cursor: int) -> dict
```

Tab completion (runs on the shell channel; only when the kernel is idle).

#### `KernelSession.shutdown()`

```python
shutdown()
```

#### `KernelSession.to_dict()`

```python
to_dict() -> dict
```

### class `KernelPool`

```python
class KernelPool:
```

All kernels of a Hub process, with per-user and total limits and an idle culler.

**Constructor**

```python
KernelPool()
```

#### `KernelPool.find()`

```python
find(owner_id: str, workspace: str, key: str) -> KernelSession | None
```

#### `KernelPool.start()`

```python
start(owner_id: str, workspace: str, key: str, env: dict, cwd: Path, on_close=None, startup: str | None=None) -> KernelSession
```

#### `KernelPool.get()`

```python
get(sid: str) -> KernelSession | None
```

#### `KernelPool.stop()`

```python
stop(sid: str)
```

#### `KernelPool.list()`

```python
list(owner_id: str | None=None) -> list[KernelSession]
```

#### `KernelPool.shutdown_all()`

```python
shutdown_all()
```

---

## `mlpilot.hub.platform`

<sub>Source: [`mlpilot/hub/platform.py`](https://github.com/DataSpoof/dataspoof-mlpilot/blob/main/mlpilot/hub/platform.py)</sub>

Command Center API (2.4): projects, datasets, Data Studio, workflows, AutoPilot, experiments,
deployments, monitoring summaries, governance and platform settings.

These routes extend the Hub (`mlpilot.hub.app`) and reuse its authentication, roles,
OPA policy, quotas, usage metering and tamper-evident audit trail. Every write is audited.

AutoPilot runs execute the orchestration engine (`mlpilot.orchestration`) in a background
thread of the Hub process, in `AC_HUB_RUNS` (default `./hub-runs`); for heavy workloads run
the Hub with several workers or point AutoPilot at a dedicated worker host. Deployments here are
the control-plane record (which version serves where, with which strategy and traffic share);
serving itself runs through `mlpilot serve` / `mlpilot docker` / SageMaker.

### class `ProjectIn`

```python
class ProjectIn(BaseModel):
```

### class `ProjectUpdate`

```python
class ProjectUpdate(BaseModel):
```

### class `StudioIn`

```python
class StudioIn(BaseModel):
```

### class `StudioSave`

```python
class StudioSave(BaseModel):
```

### class `WorkflowIn`

```python
class WorkflowIn(BaseModel):
```

### class `DatasetProjectIn`

```python
class DatasetProjectIn(BaseModel):
```

### class `PlanIn`

```python
class PlanIn(BaseModel):
```

### class `AutopilotIn`

```python
class AutopilotIn(BaseModel):
```

### class `ApproveStepIn`

```python
class ApproveStepIn(BaseModel):
```

### class `DeploymentIn`

```python
class DeploymentIn(BaseModel):
```

### class `PolicyIn`

```python
class PolicyIn(BaseModel):
```

### class `RiskIn`

```python
class RiskIn(BaseModel):
```

### `add_platform_routes()`

```python
def add_platform_routes(app, deps: SimpleNamespace)
```

Register the Command Center routes on the Hub `app` (called by `create_app`).

---

## `mlpilot.hub.policy`

<sub>Source: [`mlpilot/hub/policy.py`](https://github.com/DataSpoof/dataspoof-mlpilot/blob/main/mlpilot/hub/policy.py)</sub>

Policy as code for the Hub with Open Policy Agent (OPA).

The Hub's own roles (viewer < data_scientist < approver < admin) are always enforced. With OPA
configured, every authorised request is *also* sent to OPA, which can deny it (deny-overrides),
and every promotion is checked against OPA's promotion rules in addition to the workspace
policy. Policies live in Rego files you version and review like code; `deploy/opa` has a
ready-to-use set with tests (`opa test deploy/opa/policies`).

Configuration: `AC_HUB_OPA_URL` (e.g. `http://opa:8181`), optional `AC_HUB_OPA_TOKEN`
(bearer token if OPA runs with authentication), `AC_HUB_OPA_PACKAGE` (default
`mlpilot`) and `AC_HUB_OPA_FAIL_OPEN=1` to allow requests when OPA is unreachable
(default: fail closed - the request is refused with 503).

Queried documents:

* `data.<package>.authz.allow` (bool) and `data.<package>.authz.reasons` (list of strings).
  Input: `user` (id, email, is_admin, is_service), `workspace`, `role`,
  `required_role`, `request` (method, path).
* `data.<package>.promotion.deny` (set of messages). Input: `workspace` (name, policy,
  require_approval), `model` (name, version, stage, metrics, signed, task, description,
  stage_history), `to_stage`, `user`.

### class `PolicyUnavailable`

```python
class PolicyUnavailable(RuntimeError):
```

OPA could not be reached (or answered with an error) and the policy fails closed.

### class `OPAPolicy`

```python
class OPAPolicy:
```

**Constructor**

```python
OPAPolicy(url: str, *, package: str='mlpilot', token: str | None=None, timeout: float=2.0, fail_open: bool=False)
```

#### `OPAPolicy.from_env()` *(classmethod)*

```python
from_env() -> 'OPAPolicy | None'
```

#### `OPAPolicy.query()`

```python
query(document: str, input_: dict)
```

The value of `data.<package>.<document>` for `input_` (`None` if undefined).

#### `OPAPolicy.authorize()`

```python
authorize(input_: dict) -> tuple
```

`(allowed, reasons)`. When OPA is unreachable: `fail_open` decides.

#### `OPAPolicy.promotion_denials()`

```python
promotion_denials(input_: dict) -> list
```

---

## `mlpilot.hub.security`

<sub>Source: [`mlpilot/hub/security.py`](https://github.com/DataSpoof/dataspoof-mlpilot/blob/main/mlpilot/hub/security.py)</sub>

Hub authentication (OIDC bearer tokens + API tokens), RBAC and the hash-chained audit log.

### class `AuthError`

```python
class AuthError(Exception):
```

**Constructor**

```python
AuthError(status: int, message: str)
```

### `hash_token()`

```python
def hash_token(token: str) -> str
```

### `create_token()`

```python
def create_token(session, user: User, name: str, days: int | None=90) -> str
```

Create an API token; returns the token (shown once — only its hash is stored).

### `user_from_api_token()`

```python
def user_from_api_token(session, token: str) -> User
```

### class `OIDCVerifier`

```python
class OIDCVerifier:
```

Validates OIDC access/ID tokens (JWT) against the issuer's published keys (JWKS).

Configure with `AC_OIDC_ISSUER` and `AC_OIDC_AUDIENCE` (and optionally `AC_OIDC_JWKS_URL`;
by default it is discovered from `<issuer>/.well-known/openid-configuration`).

**Constructor**

```python
OIDCVerifier(issuer: str, audience: str, jwks_url: str | None=None, *, leeway: int=30)
```

#### `OIDCVerifier.claims()`

```python
claims(token: str) -> dict
```

#### `OIDCVerifier.from_env()` *(classmethod)*

```python
from_env()
```

### `user_from_claims()`

```python
def user_from_claims(session, claims: dict, *, group_roles: dict | None=None, group_claim: str='groups') -> User
```

Find or create (just-in-time provisioning) the user for verified OIDC claims.

`group_roles` maps identity-provider groups to workspace roles, e.g.
`{"ml-admins": ("*", "admin"), "churn-team": ("churn", "data_scientist")}` — memberships
are synced on every login, so access follows the identity provider.

### `role_in()`

```python
def role_in(session, user: User, workspace: Workspace) -> str | None
```

### `require_role()`

```python
def require_role(session, user: User, workspace: Workspace, minimum: str) -> str
```

### `audit()`

```python
def audit(session, actor: str, action: str, *, workspace: str | None=None, target: str | None=None, details: dict | None=None, ip: str | None=None) -> AuditEntry
```

### `verify_audit_chain()`

```python
def verify_audit_chain(session) -> dict
```

Recompute every hash. Any edited, deleted or reordered entry breaks the chain.

---

## `mlpilot.hub.storage`

<sub>Source: [`mlpilot/hub/storage.py`](https://github.com/DataSpoof/dataspoof-mlpilot/blob/main/mlpilot/hub/storage.py)</sub>

Artifact storage for the Hub: a local/NFS directory, or object storage via fsspec
(`s3://bucket/prefix` with s3fs, `gs://` with gcsfs, `az://` / `abfs://` with adlfs).

Artifacts are stored as immutable `.tar.gz` blobs keyed by workspace / model / version, each
with its SHA-256 recorded in the database and re-checked on download.

### `tar_directory()`

```python
def tar_directory(path) -> bytes
```

A model directory as a deterministic .tar.gz (sorted entries, no owner/time metadata).

### `untar_to()`

```python
def untar_to(blob: bytes, dest) -> Path
```

Extract an artifact safely: only regular files, no absolute paths, no '..' (zip-slip).

### `sha256()`

```python
def sha256(data: bytes) -> str
```

### class `ArtifactStore`

```python
class ArtifactStore:
```

`ArtifactStore("/var/lib/hub/artifacts")` or `ArtifactStore("s3://ml-artifacts/hub")`.

**Constructor**

```python
ArtifactStore(root: str)
```

#### `ArtifactStore.put()`

```python
put(blob: bytes, *parts) -> str
```

#### `ArtifactStore.delete()`

```python
delete(uri: str) -> None
```

Remove one object (used for superseded training checkpoints only; everything else is immutable).

#### `ArtifactStore.get()`

```python
get(uri: str) -> bytes
```

---

## `mlpilot.hub.worker`

<sub>Source: [`mlpilot/hub/worker.py`](https://github.com/DataSpoof/dataspoof-mlpilot/blob/main/mlpilot/hub/worker.py)</sub>

The MLPilot worker: runs a cluster's queued jobs and reports back to the Hub.

    mlpilot hub worker --url https://hub.example.com --workspace team --cluster train-gpu-cluster
    # token in AC_HUB_TOKEN (a service account's, with the data_scientist role)

It sends a heartbeat (hardware, CPU / GPU / memory use) every 30 seconds, claims the oldest queued job
of its cluster, runs it, streams progress, metrics and logs, honours pause and cancel, and finishes
it. What it runs, by job:

* **training** (`config.spec`): `mlpilot.dl.train` on the job's dataset; epoch metrics go to
  the experiment run, the best checkpoint and the model are stored with the run, and with
  `register_as` the model becomes a new registry version;
* **batch** scoring (`config.dataset_id` and a model version): predictions in batches, saved as a
  new dataset;
* **commands** (`config.command`, e.g. an ETL step): only on workers started with
  `--allow-commands`, with the schedule's timeout.

`--backend kubernetes` runs each claimed job as a Kubernetes Job instead (`mlpilot hub run-job`
in a pod, with the job's CPU / memory / GPU requests), applied with `kubectl`.

### class `Cancelled`

```python
class Cancelled(Exception):
```

### `run_training()`

```python
def run_training(client: HubClient, job: dict) -> dict
```

### `run_automl()`

```python
def run_automl(client: HubClient, job: dict) -> dict
```

Re-fit an AutoML model on a dataset (e.g. newer data after drift) and register it as a new version.

### `run_batch()`

```python
def run_batch(client: HubClient, job: dict) -> dict
```

### `run_command()`

```python
def run_command(client: HubClient, job: dict, *, allow: bool) -> dict
```

### `run_job()`

```python
def run_job(client: HubClient, job: dict, *, allow_commands: bool=False) -> str
```

Run one claimed job to the end and report it; returns its final status.

### `k8s_manifest()`

```python
def k8s_manifest(job: dict, *, image: str, namespace: str, token_secret: str, hub_url: str, service_account: str | None=None) -> dict
```

A Kubernetes Job that runs one claimed MLPilot job (`mlpilot hub run-job`) with its resource requests.

### class `Worker`

```python
class Worker:
```

**Constructor**

```python
Worker(client: HubClient, workspace: str, cluster: str, *, name: str | None=None, backend: str='process', allow_commands: bool=False, poll: float=5.0, image: str | None=None, namespace: str='default', token_secret: str='mlpilot-worker-token', kubectl: str='kubectl', kinds=None)
```

#### `Worker.beat()`

```python
beat()
```

#### `Worker.once()`

```python
once() -> str | None
```

Claim and run one job; returns its final status (None when nothing was queued).

#### `Worker.submit_k8s()`

```python
submit_k8s(job: dict) -> str
```

#### `Worker.run_forever()`

```python
run_forever(*, max_jobs: int | None=None)
```

#### `Worker.stop()`

```python
stop()
```

### `run_one()`

```python
def run_one(job_id: str, *, allow_commands: bool=False) -> str
```

Inside a Kubernetes pod: run a job that a worker already claimed (`mlpilot hub run-job`).
