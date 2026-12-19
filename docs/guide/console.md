# MLPilot Console

The console is the enterprise web interface of the MLPilot Hub. It covers compute, the data lake, monitoring,
deployments and models in one application.

```bash
pip install "dataspoof-mlpilot[server]"
mlpilot hub create-admin            # prints an API token (once)
mlpilot hub serve                   # http://127.0.0.1:8080 , sign in with the token
```

To see every screen with data straight away, build a demo workspace. Then sign in with the token the
command prints:

```bash
mlpilot hub demo                    # about 90 seconds
```

## Architecture

| Layer | Technology |
|---|---|
| Web app | React 18, TypeScript, Vite, Tailwind CSS, TanStack Query, React Router, Recharts, lucide icons |
| Packaging | Built into `mlpilot/hub/web` and served by the Hub at `/`, so there is no separate web server. Client-side routes fall back to `index.html`. The previous Command Center stays at `/classic`. |
| API | FastAPI routes in `mlpilot.hub.console_api`, on the Hub's authentication, roles, OPA policy, quotas and hash-chained audit log |
| Data | The Hub database (PostgreSQL in production, SQLite for development) and its artifact store (disk, S3, GCS or Azure) |
| Security | Bearer tokens kept in the browser tab only (never in URLs), a strict CSP (no inline scripts, self-hosted fonts), and every write audited |

## Screens

| Area | Screens |
|---|---|
| Workspace | Notebooks, SQL Editor, Python Console, Data Explorer, Experiments ([guide](workspace.md)) |
| Models | Model Registry: summary, ROC, feature importance, lineage, deployment status, predictions, versions. Model Compare: up to 5 models, metrics, ROC curves, resources, cost. Model Serving. |
| Deployments | Overview, Deploy Model (a 4-step wizard with real pre-deployment checks), Deployment Registry, Release & Rollback, A/B Testing, Batch Jobs |
| Intelligent Execution | Plan from a goal (quality threshold, budget, time limit): candidate plans with predicted quality, time, cost and memory, run one as a job, predicted against actual. Allocate compute: spend a budget where it pays, decision by decision ([guide](compute-intelligence.md)) |
| Dataset journey | **Datasets → Journey** (`GET /api/datasets/{id}/journey`): a dataset's project and everything that happened after it arrived, across its versions. The stages are data, quality, analysis, training, models, deployment and monitoring, each with a status and the next step to take. The timeline lists every upload, quality check, dashboard, report, AutoPilot or AutoML run, training job, goal plan, allocation, registered model, deployment and incident, with who did it and why it failed. You can put a dataset in a project there (`PUT /api/datasets/{id}/project`), or choose its project when you upload it. |
| Monitoring | Model Monitoring (with business value and a retraining advisor), Data Monitoring, Drift Detection, Alerts & Incidents |
| Compute | Compute Overview; ZeroGPU (plan and train on data larger than RAM under a memory budget, with a budget explorer; [guide](zerogpu.md)); Clusters (with their workers) (utilization, events, autoscaling, scale / stop / restart); Jobs (filters, trends, a detail panel with logs, artifacts, live utilization and training curves; submit deep-learning training or batch scoring); Scheduling (cron and one-time schedules, a run calendar, SLA health); Images & Environments (container images, scans, pinned Python environments, generated Dockerfiles); Cost & Usage (spend by project, user, experiment, cluster and job type; idle and over-sized clusters) |
| Governance | Overview (health score, compliance trend, AI risk, violations, model lifecycle, a regulatory self-assessment, access, lineage, audit activity), Access Control, Policies, Compliance, Model Governance (approvals), Risk & Bias, Audit Log, Lineage |
| AutoBI | Overview (KPI cards, trend, category, regions, AI insights, top products, Ask MLPilot AI), Interactive Analysis (fields, pivot, correlation, distribution, map, SQL, AI Co-Pilot), Reports (AI Report Builder, templates, schedules, downloads), Saved Dashboards (folders, favourites, sharing, versions, alert rules, auto refresh) and Model Performance ([guide](autobi.md)) |
| Platform | Home, Projects, Datasets, Pipelines, AutoML (AutoPilot), Data Lake, Settings, the Tabular engine overview (distribution, storage, quality, usage, profiling, lineage) and the other ML engine pages |

## Getting around

* **Ctrl K** (**⌘ K** on a Mac), or the search box in the header, opens the command palette. Type to jump to any
  page, or two letters or more to search datasets, projects, models, deployments and jobs. Use ↑ ↓ to move, Enter
  to open and Esc to close. Actions (refresh all data, settings, sign out) are there too.
* **Your work and sample data are kept apart.** The workspace menu (your name, top right) lists your workspaces
  first and sample data apart, labelled *sample*. The console opens one of your own workspaces, never a sample
  one, unless you switch to it yourself. Inside a sample workspace, a banner says so, with a button back to your
  own. `mlpilot hub demo` puts its data in a sample workspace (`demo`) and creates an empty `my-workspace` for you.
* Below 1024 px the sidebar becomes a drawer behind the menu button, and the search icon opens the palette.
* Motion is short and functional. Anything you trigger finishes within 250 ms, and the palette and page changes
  don't animate at all. With the operating system's *reduce motion* setting on, movement is replaced by fades.

## Where every number comes from

The console invents nothing. Each figure is either computed by MLPilot or reported by a component:

| Figure | Source |
|---|---|
| AutoBI KPIs, charts, answers, insights and reports | `mlpilot.autobi` on the stored dataset version: validated query specs run in Polars; Claude (when enabled) only turns a question into a spec, and never sees rows |
| Drift (PSI, levels, distributions, segments) | `POST /api/workspaces/{ws}/drift/reports` runs `mlpilot.monitoring.drift` on two dataset versions |
| Data quality (score, dimensions, issues) | `check_quality` on every dataset version, or on a uniform sample for lake datasets |
| Lake datasets of any size | `POST /api/workspaces/{ws}/lake/datasets` registers a URI in place: rows from Parquet footers, real bytes, a sampled profile |
| Batch jobs | Really run: the model artifact is loaded, the dataset is scored in batches, and the output is saved as a gold dataset version. Progress, speed, core hours and cost are tracked as it runs. |
| A/B significance | A Welch t-test over the per-window metrics that the router reports (`POST /api/ab-tests/{id}/observations`) |
| Pre-deployment checks | Artifact checksum, model load, Python version, Docker build context, a health-check prediction, resources, and the workspace production policy |
| Release pipeline times | The measured time of those checks |
| Incident root cause | Ranked evidence from the drift reports on the model and its datasets, monitoring results and recent releases. The confidence comes from the strength of that evidence. |
| Cluster utilization | `POST /api/compute/clusters/{id}/metrics` from cluster agents. A `local` cluster is this machine, sampled with psutil. |
| Serving traffic, latency, uptime, requests | `POST /api/deployments/{id}/telemetry` from model servers |
| Live model quality per day and segment | Metric points on `model:<name>` and `model:<name>\|<segment>` |
| Compute spend | The recorded cost of each job (cluster hourly rate × run time) |
| Deployment cost | An estimate from a price list per vCPU, GB and GPU hour. Override it with `AC_HUB_PRICE_VCPU`, `AC_HUB_PRICE_GB` and `AC_HUB_PRICE_GPU`. |
| Schedules and their runs | `POST /api/workspaces/{ws}/schedules`. A schedule with a batch configuration really runs in the Hub; others queue a job for their cluster's worker. See [Scheduling](#scheduling). |
| SLA, on-time and missed runs | Runs that finished within the schedule's timeout; runs that started within 5 minutes of their fire time; fire times in the period with no run |
| Container images, pulls, builds | Pushed by CI and the registry: `POST /api/workspaces/{ws}/images` (one build), `POST /api/images/{id}/events` (pulls, builds) |
| Vulnerability scans | `PUT /api/images/{id}/scan` from CI, or `POST /api/images/{id}/scan/run`, which runs Trivy on the Hub when it is installed. Critical or high findings fail a scan. |
| Python environments | Pinned package lists from a requirements file, or captured from the Hub's own interpreter; `GET /api/environments/{id}/dockerfile` renders the Dockerfile to build them |
| Governance status of assets | Datasets by quality score (90 / 75 / 60), staging and production models by failed gates and policy rules, deployments by the model they serve, pipelines by their latest AutoPilot run |
| Policy violations | Refusals in the audit log (`model.promotion_blocked`, `access.denied_by_policy`) and what is non-compliant right now |
| Regulatory panel | A self-assessment: which MLPilot controls are in place (audit chain verifies, roles, two-person approval, risk classes, drift monitoring, incidents, documentation, lineage, quality checks), mapped to each framework's themes. It is not a certification. |
| Tabular usage | How often jobs, models, drift reports and derived versions reference each dataset |
| Goal plans | Pilot fits on growing samples of the dataset, extrapolated along a fitted learning curve (`mlpilot.mci.plan_goal`). Actuals come from the job that ran the plan. |
| Training estimates | A few real training steps on a sample, scaled to the dataset's row count (`mlpilot.mci.estimate_training`) |
| Idle and over-sized clusters | Cluster CPU metrics: idle is under 10% on average over 24 hours with no jobs; over-sized is a 95th percentile under 40% over 7 days |
| Model value per day | The business case you set (`PUT .../models/{name}/business`) applied to the validated confusion matrix, and to live precision / recall when monitoring reports them |

### The demo workspace

`mlpilot hub demo` uses the real paths above wherever it can:

- datasets are uploaded through the API;
- several AutoML models are trained, with real holdout metrics, ROC curves and feature importance;
- models are promoted through the two-person approval;
- deployments pass the wizard's checks;
- drift reports are computed on daily batches;
- a batch job scores a dataset, and a scheduled batch job runs once;
- a promotion is refused by the workspace policy (a real policy violation);
- the `hub-runtime` Python environment is captured from the machine that runs the demo;
- the A/B test uses bootstrap windows of the two versions' real holdout predictions.

There is no live traffic in a demo, so some data is **simulated**. The audit log records exactly which
(`demo.seeded`):

- request, latency, uptime and utilization time series;
- the records of remote clusters;
- lake activity counts;
- the history of earlier jobs and incidents;
- the run history of the cron schedules;
- the container registry: image records, pulls, builds and scan results;
- the compliance history before the day of the demo.

## Scheduling

Schedules fire when the tick runs. Either let the Hub run its own scheduler thread:

```bash
AC_HUB_SCHEDULER=1 mlpilot hub serve          # ticks every 30 s (AC_HUB_SCHEDULER_INTERVAL)
```

or call `POST /api/workspaces/{ws}/schedules/tick` from an external cron or Kubernetes CronJob
(admins only). Run one ticker per Hub deployment. Fire times that passed while nothing ticked are
not back-filled: the latest due time runs once and the earlier ones count as missed runs. A schedule
with `depends_on` waits until the latest run of each dependency succeeded. Cron times are UTC; full
cron expressions need `croniter` (in the `hub` extra).

## Developing the console

```bash
cd console
npm install
npm run dev        # http://localhost:5173 , proxies /api to a Hub on :8080
npm run build      # type-checks, then writes mlpilot/hub/web
```
