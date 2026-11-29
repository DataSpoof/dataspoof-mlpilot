# Command Center

The Hub's web interface is a Command Center with twelve workspaces. Start it with
`mlpilot hub serve` (see [Hub](hub.md) for deployment, SSO and roles) and sign in with an API token.

| Screen | What you do there |
|---|---|
| **Dashboard** | counts, runs and approvals waiting, model health, recent activity |
| **AutoPilot** | describe a goal in plain English → review the drafted goal and the workflow graph → run → approve gated steps (someone other than the requester) → follow steps, metrics, the run report and the industry report; *Reproduce* re-runs the same goal on the same dataset version |
| **Projects** | group datasets, workflows, runs and models; launch AutoPilot for a project; pause / archive |
| **Data Studio** | pick steps from the library (79), set parameters, preview the effect on a sample (rows, columns, missing values, duplicates, per-step report), then save the result as a new dataset version with its lineage |
| **Datasets** | upload CSV / Parquet / JSON / Excel; each upload is a version with a profile, quality score, industry analysis (KPIs, rule violations, use cases, column mapping), version comparison and **impact analysis** (models, live deployments, workflows and derived data that depend on it) |
| **Workflow Builder** | define a goal (target, task, gates, industry pack, approvals, schedule), validate it, see the DAG and the YAML, save versions, run a saved workflow on a dataset |
| **Experiments** | runs grouped by experiment, best metrics, run comparison with a metric chart |
| **Model Registry** | versions, stages, metrics, risk, signatures, downloads; stage changes; production requests and four-eyes approvals |
| **Deployments** | record which version serves where - direct, canary (with a traffic share), shadow or blue / green - promote to 100% or roll back to the previous version; health from monitoring |
| **Monitoring** | per model: drift share and metric trends, alerts, and the likely root cause with suggested actions |
| **Governance** | the policy engine (metric floors / ceilings, signed models, mandatory risk review, highest allowed risk), per-version compliance, risk classification, approval history, the tamper-evident audit trail |
| **Settings** | members and roles, API tokens, installed engines and capability packages, industry packs, glossary search |

## How AutoPilot runs

A run executes the [autonomous engine](enterprise-operations.md) on the stored dataset version in a
background job of the Hub (directory `AC_HUB_RUNS`, default `./hub-runs`). Steps that need approval
stop the run; approving in the UI (or `POST /api/autopilot/runs/<id>/approve`) resumes it. When the
run succeeds its model is published to the workspace registry - in the stage the run reached, with
the approvers recorded in the audit trail - and logged as an experiment run.

Run several Hub workers (`mlpilot hub serve --workers 4`) or a dedicated Hub for heavy AutoPilot
workloads. `AC_HUB_AUTOPILOT_SYNC=1` runs jobs inside the request (tests, single-shot servers).

## Deployments are records

The Deployments screen is the control plane: the source of truth for which model version serves
in which environment with which strategy. The serving itself runs where you choose:
`mlpilot serve` / `mlpilot container` / `mlpilot docker`, SageMaker (`mlpilot deploy-sagemaker`),
or your own platform reading `GET /api/workspaces/<ws>/deployments`. Staging deployments need the
model in staging; production deployments need an approver, the model in production and a passing
workspace policy.

## API

Everything the UI does is an API call (`/docs` has the OpenAPI schema). The Command Center routes:

| Area | Endpoints |
|---|---|
| Overview | `GET /api/workspaces/{ws}/overview` |
| Projects | `POST/GET /api/workspaces/{ws}/projects`, `GET/PATCH /api/projects/{id}` |
| Datasets | `POST/GET /api/workspaces/{ws}/datasets`, `GET /api/datasets/{id}`, `…/preview`, `…/compare/{other}`, `…/impact` |
| Data Studio | `GET /api/studio/steps`, `POST /api/datasets/{id}/studio/preview`, `…/studio/save` |
| Workflows | `GET /api/tools`, `POST /api/workflows/validate`, `POST/GET /api/workspaces/{ws}/workflows` |
| AutoPilot | `POST /api/workspaces/{ws}/autopilot/plan`, `POST/GET …/autopilot/runs`, `GET /api/autopilot/runs/{id}`, `…/manifest`, `…/approve`, `…/reproduce` |
| Experiments | `GET /api/workspaces/{ws}/experiments`, `…/experiments/{name}/compare` |
| Deployments | `POST/GET /api/workspaces/{ws}/deployments`, `POST /api/deployments/{id}/promote`, `…/rollback` |
| Monitoring | `GET /api/workspaces/{ws}/monitoring/summary` |
| Governance | `GET /api/workspaces/{ws}/governance`, `PUT …/policy`, `PUT …/models/{m}/versions/{v}/risk` |
| Platform | `GET /api/platform`, `GET /api/domains/{name}`, `GET /api/glossary?q=` |

Every write is checked against the caller's role (viewer < data_scientist < approver < admin), OPA
policy when configured, organisation quotas, and recorded in the audit trail.
