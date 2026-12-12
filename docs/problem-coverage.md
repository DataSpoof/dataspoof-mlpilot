# Problem coverage

This page maps 100 problems that ML teams report with existing platforms to what MLPilot does about each
one. The list comes from DataSpoof's market research (December 2026), which combined:

- practitioner surveys (State of Production ML 2025, Kubeflow 2022 and 2026);
- a study of 6,345 Stack Overflow posts and 2,103 GitHub issues;
- G2 reviews and community discussions.

The research is a starting inventory, not a representative survey. The interviews it recommends are
how to rank these problems.

Each problem has one of three statuses:

- **Addressed:** MLPilot has a working capability for it.
- **Partly:** part of the problem is handled, and the gap is named.
- **Not yet:** nothing specific exists.

The Where column names the Python module, Console screen or Hub endpoint. The Tests column names the
test file that exercises it, or says none yet.

| Status | Count |
|---|---|
| Addressed | 71 |
| Partly | 26 |
| Not yet | 3 |

## A. Data acquisition and ingestion

| # | Problem | Status | Where | Tests |
|---|---|---|---|---|
| 1 | Multiple data sources | Addressed | `mlpilot.ingestion`: files, cloud storage, HTTP, REST, SQL, Snowflake, BigQuery behind one `ingest()` | test_ingestion |
| 2 | Authentication complexity | Partly | Source credentials come from `mlpilot.secretstore` or the environment, and are redacted in logs. Each source still has its own credential settings. | test_secretstore, test_ingestion |
| 3 | Slow ingestion | Addressed | Lazy Parquet scans with column projection; `mlpilot.bigdata` streaming and parallel readers | test_bigdata |
| 4 | API rate limits | Addressed | `RESTSource` honours `Retry-After`, backs off and retries | test_ingestion |
| 5 | Schema inconsistency | Partly | `infer_types` and data contracts catch a field whose type or name differs. Mapping the same field across sources is still manual. | test_ingestion, test_quality |
| 6 | Encoding problems | Partly | Cleaning normalises Unicode. Readers assume UTF-8 and don't detect other encodings. | test_cleaners |
| 7 | File format fragmentation | Addressed | `read_file` detects CSV, JSON / NDJSON, Parquet, Excel, Avro, Arrow and IPC | test_ingestion |
| 8 | Incremental ingestion | Addressed | `IncrementalLoader` keeps a watermark, so only new rows are read | test_ingestion |
| 9 | Failed ingestion recovery | Addressed | Batches commit with their watermark, so an interrupted load resumes from the last batch | test_ingestion, test_fault_injection |
| 10 | Data lineage | Addressed | `mlpilot.lineage`, dataset fingerprints, run → dataset → model links; **Governance → Lineage** | test_lineage_and_catalogs |

## B. Data cleaning and preprocessing

| # | Problem | Status | Where | Tests |
|---|---|---|---|---|
| 11 | Missing values | Addressed | Automatic imputation strategies in `mlpilot.cleaning`, each recorded in the pipeline | test_cleaners, test_core |
| 12 | Duplicate records | Partly | Exact duplicates in cleaning; near-duplicate images and video by perceptual hash. Near-duplicate table rows aren't detected. | test_cleaners, test_media |
| 13 | Outlier handling | Addressed | Outlier detection with reasons; `mlpilot.anomaly` separates anomalies from valid extremes | test_cleaners, test_advanced |
| 14 | Inconsistent data types | Addressed | `infer_types` pipeline (numbers, dates, booleans stored as text) | test_ingestion |
| 15 | Data validation | Addressed | `mlpilot.quality` contracts: one definition used in pipelines, ingestion and serving | test_quality |
| 16 | Expensive transformations | Addressed | Polars and Rust kernels; `mci.Profiler` finds the costly step; `ComputeCache` skips it when its inputs are unchanged | test_mci |
| 17 | Data leakage | Addressed | `mlpilot.features.leakage` (target leakage, ID-like and future columns); splitting by time and group | test_features, test_splitting |
| 18 | Class imbalance | Addressed | AutoML detects imbalance, then reweights or resamples and reports balanced metrics | test_automl |
| 19 | High-cardinality columns | Addressed | Frequency and target encoding with an "other" bucket | test_features |
| 20 | Repeated preprocessing | Addressed | `ComputeCache.fit_transform` reuses unchanged pipeline prefixes with their fitted state | test_mci |

## C. Data storage and large-scale processing

| # | Problem | Status | Where | Tests |
|---|---|---|---|---|
| 21 | RAM limitations | Addressed | `mlpilot.bigdata.open_dataset` streams out of core; `estimate_frame` says whether it fits before loading; ZeroGPU (`MLPilot.Engine`) trains on data larger than RAM under `max_memory` | test_bigdata, test_mci, test_zerogpu |
| 22 | Memory duplication | Partly | `AdaptiveBatcher` and `SpillStore` bound memory; the profiler shows memory growth per step. Copies inside your own code aren't removed. | test_bigdata, test_mci |
| 23 | Out-of-memory errors | Addressed | Memory estimates before running; `dl` halves the batch and retries on CUDA OOM; spilling in `bigdata`; the ZeroGPU memory governor shrinks batches under pressure and checkpoints before a budget stop (`resume=True`) | test_dl, test_bigdata, test_zerogpu |
| 24 | Inefficient serialization | Partly | Arrow / Polars end to end and zero-copy where the libraries allow. Not measured per conversion. | – |
| 25 | Slow disk I/O | Addressed | The profiler classifies io-bound stages and advises projection and columnar formats | test_mci |
| 26 | Poor partitioning | Partly | `bigdata.plan` sizes partitions. Existing partition layouts aren't analysed. | test_bigdata |
| 27 | Data skew | Addressed | Skew detection in `bigdata` observability, per partition | test_bigdata, test_observability |
| 28 | Shuffle overhead | Partly | The planner avoids distributing work that fits on one machine. Shuffles inside Spark or Ray aren't tuned. | test_bigdata |
| 29 | Small-file problem | Addressed | The ZeroGPU planner warns when most files are small; `mlpilot.zerogpu.compact` rewrites them as ~256 MB Parquet files in bounded memory | test_zerogpu |
| 30 | Repeated data scans | Addressed | `ComputeCache` keys results by data content, so a repeated scan is a cache hit | test_mci |

## D. Exploratory data analysis and feature engineering

| # | Problem | Status | Where | Tests |
|---|---|---|---|---|
| 31 | Slow EDA | Addressed | Sampled profiling (`mlpilot.quality.profile`); **Workspace → Data Explorer** | test_quality, test_workspace_studio |
| 32 | Expensive correlations | Addressed | Correlations on a sample, in the explorer and in profiles | test_workspace_studio |
| 33 | Manual feature engineering | Addressed | Feature generators (dates, text, interactions) and domain packs in `mlpilot.domains` | test_features, test_domains |
| 34 | Feature duplication | Addressed | `mlpilot.feature_store`: features are defined once and reused by name | test_data_versions_and_feature_store |
| 35 | Feature consistency | Addressed | One fitted pipeline is saved with the model and used in serving; feature store point-in-time joins | test_deploy, test_data_versions_and_feature_store |
| 36 | Feature selection | Addressed | `mlpilot.features.selection` | test_features |
| 37 | Feature explosion | Addressed | Capped encodings ("other" bucket), selection after generation | test_features |
| 38 | Feature leakage | Addressed | Leakage checks and time-aware feature-store reads (see 17, 35) | test_features |
| 39 | Feature documentation | Partly | Feature-store entries have a description and owner. There's no catalogue page in the Console. | test_data_versions_and_feature_store |
| 40 | Feature store complexity | Addressed | A file-backed feature store with no extra infrastructure; Feast when you already run it | test_data_versions_and_feature_store |

## E. Model development and experimentation

| # | Problem | Status | Where | Tests |
|---|---|---|---|---|
| 41 | Algorithm selection | Addressed | AutoML; `mci.plan_goal` predicts each candidate's quality, time and cost from pilots | test_automl, test_mci |
| 42 | Hyperparameter tuning | Addressed | Optuna with pruning (`dl.tune`, AutoML); **Experiments → What moved the metric** shows which parameters matter | test_dl, test_intelligence |
| 43 | Experiment duplication | Addressed | **Experiments → Wasted runs**: exact repeats (parameters, data, code) and their cost | test_intelligence |
| 44 | Reproducibility | Addressed | Run manifest (code commit, data fingerprints, parameters, environment, compute); seeded training with exact resume | test_workspace_studio, test_dl |
| 45 | Dependency conflicts | Addressed | `mlpilot.environments` locks and checks environments; **Compute → Images & Environments** | test_environments |
| 46 | Experiment comparison | Addressed | **Experiments → Compare**: metrics, differing parameters, curves, artifacts, environment, cost | test_workspace_studio, test_intelligence |
| 47 | Long training cycles | Addressed | Time estimates before running; early stopping; learning curves show when more data won't help | test_dl, test_mci |
| 48 | GPU underutilisation | Partly | `data_wait_pct` per epoch and `data_wait_share` in estimates show a GPU waiting for data. They don't fix the input pipeline. | test_dl, test_mci |
| 49 | VRAM limitations | Addressed | Measured peak memory and the largest batch that fits; automatic batch halving on OOM; mixed precision | test_dl, test_mci |
| 50 | Poor experiment prioritisation | Addressed | Goal plans rank candidates by predicted quality per dollar; learning curves predict the ceiling | test_mci, test_intelligence |

## F. Deep learning and LLM training

| # | Problem | Status | Where | Tests |
|---|---|---|---|---|
| 51 | Large model memory requirements | Addressed | `estimate_training` splits weights, gradients, optimiser state and activations | test_mci |
| 52 | Data-loader bottlenecks | Partly | Measured (see 48). Workers and pinned memory are configurable; nothing tunes them for you. | test_dl |
| 53 | Tokenization overhead | Not yet | Tokenised corpora aren't cached between runs (`ComputeCache.cached` can wrap a tokenizer by hand). | – |
| 54 | Attention memory | Not yet | No memory-efficient attention or gradient checkpointing in `mlpilot.dl`. | – |
| 55 | Distributed communication | Partly | DDP under `torchrun`. Communication overhead isn't measured. | test_dl |
| 56 | Checkpoint overhead | Addressed | Atomic checkpoints every N epochs; superseded checkpoints deleted from the artifact store | test_dl, test_compute_workers |
| 57 | Training instability | Addressed | Non-finite steps skipped with the learning rate halved; rollback to the last good state on divergence | test_dl |
| 58 | Failed training recovery | Addressed | Worker leases; a lost job is re-queued and resumes from its last uploaded checkpoint | test_compute_workers |
| 59 | Fine-tuning configuration | Partly | Model quantisation and compression exist. There's no LoRA / PEFT configuration in `mlpilot.dl`. | test_quantization |
| 60 | Evaluation cost | Partly | Evaluations can be cached with `ComputeCache`; holdout evaluation runs once per job. | test_mci |

## G. Pipeline orchestration and automation

| # | Problem | Status | Where | Tests |
|---|---|---|---|---|
| 61 | Too many tools | Addressed | One package and one Hub for data, experiments, registry, compute, deployment and monitoring; integrations for the tools you keep | test_real_integrations |
| 62 | Complex DAGs | Partly | Step / Pipeline core and **Pipelines**. Very large DAGs aren't visualised. | test_core, test_orchestration |
| 63 | Fragile dependencies | Partly | Data contracts between stages fail early. Downstream impact of a change isn't computed. | test_quality |
| 64 | Slow iteration | Addressed | Notebooks and a Python console on Hub kernels; jobs start in the Hub without a build-push cycle | test_workspace_studio, test_compute_workers |
| 65 | Difficult debugging | Partly | Job logs, events and metrics in one place; profiler stage reports. Distributed tracing across components is limited. | test_console |
| 66 | Retry complexity | Addressed | Retries resume from checkpoints; cached steps aren't recomputed | test_compute_workers, test_mci |
| 67 | Artifact management | Addressed | Content-addressed artifact store; runs link datasets, artifacts and models | test_hub, test_workspace_studio |
| 68 | Scheduling conflicts | Partly | Schedules, queues and per-cluster workers. No priority or fair-share scheduling. | test_console, test_compute_workers |
| 69 | Environment portability | Addressed | The same spec runs in the Hub, on a worker or on Kubernetes; environment checks | test_compute_workers, test_environments |
| 70 | Workflow visibility | Addressed | `mci.Profiler` per stage; **Compute → Jobs** with progress, logs and epoch curves | test_mci, test_console |

## H. Infrastructure, compute and cloud costs

| # | Problem | Status | Where | Tests |
|---|---|---|---|---|
| 71 | Expensive compute | Addressed | Costs predicted before running (goals, estimates); cheapest plan that meets the goal | test_mci, test_intelligence |
| 72 | Idle resources | Addressed | **Compute → Cost & Usage**: idle clusters and their waste per day | test_intelligence |
| 73 | Wrong instance selection | Addressed | Over-sized clusters with a suggested node count; memory and batch estimates | test_intelligence |
| 74 | GPU availability | Partly | `dl.select_device` picks the freest GPU; jobs queue for a cluster. No reservations or cross-cloud capacity search. | test_dl |
| 75 | CPU/GPU imbalance | Partly | Measured (see 48). | test_dl |
| 76 | Cluster startup time | Not yet | No warm pools. | – |
| 77 | Resource contention | Partly | Utilisation and disk sampling per cluster; quotas. No admission control. | test_console |
| 78 | Cost attribution | Addressed | Spend by project, user, experiment, cluster and job type; unattributed share | test_intelligence |
| 79 | Cloud configuration complexity | Partly | AWS deployment generates its own configuration. Other clouds are manual. | test_aws_deploy |
| 80 | Multi-cloud portability | Partly | Storage works on S3, GCS and Azure; compute runs anywhere Kubernetes or Python runs. Deploy automation is AWS-only. | test_bigdata |

## I. Model deployment and production

| # | Problem | Status | Where | Tests |
|---|---|---|---|---|
| 81 | Model packaging | Addressed | Self-contained model directory with manifest, checksum and generated Dockerfile | test_deploy, test_supply_chain |
| 82 | Serving complexity | Addressed | One model for online serving, batch scoring and streaming | test_deploy, test_bigdata |
| 83 | Deployment failures | Addressed | Pre-deployment checks and policy gates; load tests with SLOs | test_deploy, test_loadtest, test_model_governance |
| 84 | Scaling inference | Addressed | Autoscaling settings in deployments; load testing finds the limit | test_aws_deploy, test_loadtest |
| 85 | Latency optimisation | Addressed | Load test p50 / p95 / p99; quantisation and ONNX export | test_loadtest, test_quantization |
| 86 | Model version management | Addressed | Registry with stages and approvals | test_registry, test_hub |
| 87 | Rollbacks | Addressed | **Deployments → Release & Rollback**; canary and blue-green | test_hub, test_console |
| 88 | Hardware mismatch | Partly | Training estimates measure on the target device when it's local. Serving hardware isn't checked against training. | test_mci |
| 89 | Security controls | Addressed | Hashed tokens, RBAC, signed artifacts, secret store, rate limits, hardened serving | test_serving_hardening, test_model_security, test_secretstore |
| 90 | Integration with existing systems | Partly | REST serving, batch output to datasets and warehouses. No packaged connectors for specific business applications. | test_deploy |

## J. Monitoring, governance and maintenance

| # | Problem | Status | Where | Tests |
|---|---|---|---|---|
| 91 | Data drift | Addressed | Drift reports (PSI and statistical tests) per feature; **Monitoring → Drift Detection** | test_monitoring |
| 92 | Model drift | Addressed | Live metrics against the holdout; **Model Monitoring** | test_monitoring |
| 93 | Missing ground truth | Addressed | Label-free performance estimation (confidence-based) | test_label_free_monitoring |
| 94 | Alert fatigue | Addressed | Repeated alerts grouped into one incident within a window (`AC_HUB_ALERT_GROUP_MINUTES`) | none yet |
| 95 | Root-cause analysis | Partly | Incidents link the drifted features and segments. No automatic causal analysis. | test_incidents |
| 96 | Retraining decisions | Addressed | Break-even retraining advice from the business case; one-click retrain | test_intelligence |
| 97 | Auditability | Addressed | Tamper-evident audit chain; run manifests | test_hub, test_model_governance |
| 98 | Access governance | Addressed | Workspaces, roles, organisations and SSO | test_hub_tenancy |
| 99 | Compliance evidence | Addressed | **Governance**: framework self-assessments and compliance history; audit log export (NDJSON) | test_model_governance, test_console |
| 100 | Business impact measurement | Addressed | Value per day from the confusion matrix and live quality; loss from degradation; AutoBI dashboards, scheduled reports and KPI alert rules put the business numbers in front of the people who act on them | test_intelligence, test_autobi, test_autobi_hub |

## What's not addressed yet

- **53 Tokenization overhead:** caching tokenised corpora by content.
- **54 Attention memory:** memory-efficient attention and gradient checkpointing in `mlpilot.dl`.
- **76 Cluster startup time:** warm pools.

Two of the partly addressed problems are only partly in reach of a library:

- **74 GPU availability:** reservations and capacity search are a cloud-provider problem.
- **90 Integration with existing systems:** each business application needs its own connector.

These are candidates for the roadmap, to be ranked by the interviews the research recommends.

## The three engines the research proposes

- **Computation elimination:** `ComputeCache` (unchanged functions and pipeline prefixes), duplicate-run
  detection, early stopping, and learning curves that stop unpromising work before full runs.
- **Adaptive execution:** `mlpilot.bigdata.plan` (in-memory, streaming or distributed, with batch
  sizes), `dl.select_device` and automatic batch sizing, goal plans across CPU, GPU and algorithms, and the
  ZeroGPU Adaptive Compute Engine for data larger than RAM ([guide](guide/zerogpu.md)).
- **Predictive compute intelligence:** `estimate_frame`, `estimate_training` and `plan_goal` predict
  memory, runtime, cost, quality and out-of-memory risk before a job starts, and the Goals screen checks
  the prediction against the result.

See [Compute intelligence](guide/compute-intelligence.md).
