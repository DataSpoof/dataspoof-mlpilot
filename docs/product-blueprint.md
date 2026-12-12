# Product blueprint

MLPilot is a **unified data science and ML engineering platform**: one governed environment where
data scientists explore and train, ML engineers ship and operate models, managers see teams and
compute, and leadership governs the organisation's ML. The Python SDK (with its Rust core) is the
**engine**, the Hub is the **control plane**, and the Console is the **experience**. Specialised
execution backends plug in underneath (Dask, Ray, Spark, Kubernetes, GPU workers). The SDK isn't
rewritten into the web application.

This page maps every module to the six studios, marks what is built (with the evidence in
[the feature matrix](feature-matrix.md)), and lists what is left in order.

## The six studios

| Studio | What people do there | Built on (modules → screens) | Status |
|---|---|---|---|
| **Data Science Studio** | ingest, explore, clean, profile, test, engineer features | `ingestion`, `cleaning` / `steps` (79 steps), `quality`, `stats`, `features`, `feature_store`, `versioning`, `domains`, `bigdata` → Datasets, Data Lake, Data Explorer, SQL Editor, Notebooks, Tabular | Built |
| **ML Studio** | AutoML, supervised / unsupervised, forecasting, causal, anomaly | `automl`, `forecast`, `causal`, `anomaly`, `evaluation`, `insights` → AutoML (AutoPilot), Models, Model Compare | Built |
| **Deep Learning Studio** | train neural networks on tables, sequences, images, audio, text | `dl` (training contract, PyTorch + Keras, DDP, HPO), `vision` (AutoCV, backbones), `audio` (AutoAudio), `text` (fine-tuning) → Jobs (training), Experiments | Built (training); a visual architecture designer is not |
| **Experimentation Studio** | notebooks, experiments, pipelines, distributed jobs, reproducibility | Hub runs (metric history, artifacts, manifests), `orchestration` (AutoPilot), `bigdata` (planner, executors), workers → Notebooks, Python Console, Experiments, Pipelines, Jobs, Scheduling | Built |
| **Model Operations** | registry, serving, deployments, monitoring, retraining, rollback | `registry`, `deploy` (REST, Docker, SageMaker, ONNX, batch, load testing), `monitoring` → Deployments, Deploy Model, Release & Rollback, A/B Testing, Batch Jobs, Model / Data Monitoring, Drift, Incidents | Built; a Kubernetes serving operator (KServe / Triton) is not |
| **Enterprise Governance** | security, access, compliance, approvals, audit, cost | Hub auth (OIDC, RBAC, OPA, tenancy, quotas), `security` (signing, SBOM, scanning), `secretstore`, audit chain, cost per job → Governance, Audit Log, Settings, Compute cost | Built; SAML / SCIM and evidence export for audits are not |

**Shared execution infrastructure** (under all six): clusters and worker pools (CPU / GPU), the job
queue and workers (`mlpilot hub worker`, Kubernetes Jobs), schedules, images and environments,
storage (datasets, models, artifacts, checkpoints), the execution planner.

## Architecture

```
MLPilot Console        Projects · Workspace (notebooks, SQL, explorer, experiments) · AutoPilot · Data Lake
                       Compute · Deployments · Monitoring · Governance
        │  REST (OIDC / tokens, RBAC, OPA, audit)
MLPilot Hub            control plane: metadata DB, artifact store, scheduler, job queue, policy, cost
        │
Engines                Data (Polars / DuckDB / Rust) · ML (scikit-learn, XGBoost, LightGBM) · DL (PyTorch / Keras)
        │
Execution              in-Hub threads · workers · Kubernetes Jobs · Dask / Ray / Spark · checkpoints
        │
Compute & storage      CPU / GPU clusters · S3 / GCS / Azure / disk
```

## What's left, in order

1. **Durable execution:** re-queue a job whose worker died (worker leases with expiry), retries with
   backoff on transient failures, and Temporal or Argo backends for long pipelines.
2. **Serving on Kubernetes:** a model-serving operator, or KServe / Triton backends, with HPA / KEDA
   autoscaling, GPU serving and dynamic batching.
3. **Elastic compute:** autoscale worker pools from queue depth, spot / preemptible instances with
   checkpoint-and-requeue, scale to zero.
4. **Enterprise identity and evidence:** SAML and SCIM provisioning, attribute-based access, and an
   audit-evidence export (controls, approvals, access reviews) for SOC 2 / ISO 27001 auditors.
5. **Deep-learning breadth:** object detection and segmentation training, sequence-to-sequence,
   transformer fine-tuning jobs from the Console, and a dataset / augmentation designer.
6. **GenAI engines (later, as plugins):** RAG pipelines, LLM evaluation, fine-tuning. Keep the core
   identity (data science, ML, deep learning, MLOps) first.

## Enterprise readiness: what code can prove, and what only a real environment can

| Item | In the repository | Needs a real environment |
|---|---|---|
| Release provenance & dependency security | signed build-provenance attestations, CycloneDX SBOM, `pip-audit` and `cargo audit` on every push | – |
| Cross-platform install | CI on Linux (Python 3.11–3.13), Windows and macOS; wheels for all three | – |
| Load and stress | `mlpilot loadtest` with SLO gates | numbers from the deployment being certified (hardware, replicas, network) |
| Backup & disaster recovery | backup / restore and DR drills (`test_backup`) | a timed restore in the target cloud, with its RPO / RTO recorded |
| AWS deployment | Terraform, Helm chart, SageMaker / ECS integrations (`test_aws_deploy` with mocked AWS) | a deployment in a real account, validated end to end |
| Security testing | tests for authentication, roles, tenant isolation, OPA refusals, token revocation, tampered model artifacts and the SQL sandbox | an independent penetration test |

## Decisions for the business (not engineering)

* **Editions:** which capabilities are open source, which are enterprise-only, and which are hosted.
  The repository is MIT-licensed today, which allows commercial reuse. Decide any change for *future*
  components deliberately, with legal advice.
* **Pilots:** scope, price and success criteria of paid design-partner pilots, and the measured
  outcomes to report:
  - time from dataset to production model;
  - model quality;
  - infrastructure cost;
  - reproducibility;
  - manual work removed.
