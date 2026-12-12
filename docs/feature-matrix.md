# Verified feature matrix

What MLPilot does today, and the evidence for each claim: the test files that exercise it
(`tests/`), all run in CI. **Implemented** means tested end to end; **Partial** names what is
missing; **Not built** is listed so nobody has to guess. The tests-per-file table at the end is generated from the
suite (`scripts/feature_evidence.py`) and checked in CI. *Last updated: Unreleased (after 2.4.1).*

## By data type

| Data type | Ingest | Quality audit | Processing / features | Training | Inference & deployment | Monitoring | Evidence |
|---|---|---|---|---|---|---|---|
| Tabular | CSV, TSV, Parquet, JSON / NDJSON, Excel, Arrow, Avro, SQL, Snowflake, BigQuery, REST, S3 / GCS / Azure | quality score, contracts, schema drift, observability | 79 pipeline steps, feature pipelines, leakage checks, domain recipes | AutoML (classification, regression, clustering, forecasting, anomaly, uplift) | REST / WSGI / ASGI, Docker, SageMaker, ONNX, batch, Spark / Ray / Dask scoring | drift, performance, label-free estimates, incidents | `test_ingestion`, `test_quality`, `test_cleaners`, `test_steps_functions`, `test_features`, `test_automl`, `test_deploy`, `test_monitoring`, `test_engines` |
| Text | a column, a folder of `.txt` | empty / short / duplicate texts, imbalance | cleaning steps, language detection, spelling, profanity, PII masking, TF-IDF + SVD or sentence embeddings | AutoML on embeddings | same as tabular | drift on embedding features | `test_steps_functions`, `test_engines`, `test_legacy_cleaning` |
| Image | folders, globs, lists | corrupt, duplicates, tiny, dark, blurry, conditions (fog, rain, low light …), faces, plates | preprocessing, augmentation, colour / edge / texture features, anonymisation | AutoML on features | same as tabular | condition benchmark | `test_media`, `test_vision`, `test_engines` |
| Audio | WAV (built in), FLAC / OGG / MP3 | silent, clipped, short, DC offset, mixed rates | resample, trim, normalise, MFCC / spectral features | AutoML on features | same as tabular | drift on features | `test_media`, `test_engines` |
| Video | MP4, MOV, AVI, MKV, WebM … | unreadable, empty, short, low resolution, frozen, dark, duplicates, mixed frame rates | frame sampling (uniform / per second / per scene), scene cuts, optical-flow motion, frame extraction | AutoML on features | same as tabular | drift on features | `test_engines` |
| Multimodal | one table of values, text and media paths | per-modality coverage, missing files | per-column engines, early fusion, missing-modality indicators | AutoML on fused features | same as tabular | modality importance | `test_engines` |

**Deep learning on raw data** (beyond features + AutoML): `mlpilot.dl` trains MLP and FT-Transformer models on
tables, LSTM / GRU / RNN / 1-D CNN / Transformer models on sequences and CNNs on image arrays under one training
contract (PyTorch, with a Keras 3 adapter), with checkpoints and exact resume, DDP, GPU selection and Optuna search
(`test_dl`); vision and audio have pretrained-backbone classifiers with checkpoints, distillation and tuning
(`test_vision_engine`, `test_audio_engine`); text has transformer fine-tuning (`test_text_multilingual`).

**Not built (any modality):** object detection and tracking training, action recognition, speech recognition
training and diarisation training, LLM fine-tuning, RAG pipelines and LLM evaluation. The engines are designed so
these can arrive as plugins (`mlpilot.engines` entry points).

## By platform capability

| Capability | Status | What exists | Evidence |
|---|---|---|---|
| Modular installation | Implemented | lean core; per-capability slim distributions (13, including `dl`); lazy imports; `mlpilot engines` / `mlpilot install` | `test_engines`, `test_api_surface` |
| Engine contract & plugins | Implemented | `ModalityEngine`, `EnginePipeline`, `EngineResult`; entry-point discovery | `test_engines` |
| Domain intelligence | Implemented | 25 industry packs (419 concepts, 208 KPIs, 106 rules, 114 recipes, 131 use cases) + 749 glossary terms; detection, mapping with confirmation, KPIs, rules, recipes, use cases; company packs | `test_domains` |
| Autonomous workflow | Implemented | goal from YAML / text (rules + optional Claude), planner over registered tools, gates, approvals (four-eyes), resume, budgets, manifests | `test_orchestration`, `test_domains`, `test_command_center` |
| Deep learning engine | Implemented | `mlpilot.dl`: one training contract (`TrainSpec`: architecture, hyperparameters, config, resources) for tables, sequences and images; 8 architectures + your own; PyTorch first, Keras 3 adapter; mixed precision, early stopping, atomic checkpoints with exact resume, DDP under `torchrun` (2-process test), GPU selection and memory monitoring, Optuna search with pruning; saved models follow the artifact contract (registry, batch, serving) | `test_dl` |
| Data Science Workspace | Implemented | notebooks on real Jupyter kernels (one per notebook, signed in as the user, `.ipynb` import / export, opt-in with `AC_HUB_NOTEBOOKS=1`), a Python console, a SQL editor over the workspace's datasets (DuckDB, file and network access off), interactive EDA (distributions, correlations, scatter, group-by) | `test_workspace_studio` |
| Experiment tracking & registry | Implemented | tracker, registry with stages / approvals / risk / retirement, MLflow export; step-wise metric history, run artifacts and checkpoints, code version (git commit) and notebook lineage, comparison of up to 10 runs (parameters, metrics, curves, cost), reproducibility manifests | `test_registry`, `test_model_governance`, `test_real_integrations`, `test_workspace_studio`, `test_compute_workers` |
| Compute orchestration | Implemented | clusters, jobs, schedules (cron, one-time, dependencies, SLA health); training jobs run in the Hub or on a cluster's worker (`mlpilot hub worker`: claim, progress, pause / cancel, logs, heartbeats, GPU hours and cost); batch scoring and commands on workers; Kubernetes Jobs with GPU requests; images, environments and scans | `test_compute_workers`, `test_console` |
| Deployment strategies | Partial | REST / Docker / SageMaker blue-green; the console records canary / shadow / blue-green with promotion and rollback; a Helm chart for the Hub; **no Kubernetes operator for model serving, no KServe / Triton backends** | `test_deploy`, `test_aws_deploy`, `test_command_center`, `test_console` |
| Monitoring & incidents | Implemented | data / prediction drift, performance, label-free estimation, root-cause diagnosis, incidents; remediation retrains the model on its newest data (its training spec, or AutoML) as a new version that goes through approval | `test_monitoring`, `test_label_free_monitoring`, `test_incidents`, `test_observability`, `test_compute_workers` |
| Governance & security | Implemented | RBAC, OIDC SSO, OPA, tenancy and quotas, policy engine, risk classification, tamper-evident audit, signing, SBOM, model scanning, secrets backends, backups / DR drills; a governance overview with a regulatory self-assessment (not a certification) | `test_hub`, `test_hub_tenancy`, `test_command_center`, `test_supply_chain`, `test_secretstore`, `test_backup`, `test_console` |
| Privacy | Implemented | PII masking, membership-inference gate, monitor baselines that hold no raw rows | `test_model_privacy`, `test_legacy_cleaning`, `test_monitoring` |
| Integrations | Partial | MLflow, DVC, Feast, Evidently, Airflow, Prefect, Dagster, AWS (Glue, SageMaker), Azure Data Factory, Snowflake, BigQuery, Spark / Ray / Dask scoring; **not built: Weights & Biases, vector databases, Databricks-native jobs** | `test_real_integrations`, `test_lineage_and_catalogs`, `test_docker_stacks` |
| Web console | Implemented | the MLPilot Console (React): compute, data lake, monitoring, deployments, models, governance, the workspace (notebooks, SQL, console, explorer, experiments) and the engine pages; the earlier Command Center stays at `/classic` | `test_console`, `test_workspace_studio`, `test_command_center`, `test_hub` |
| Load testing | Implemented (tooling) | `mlpilot loadtest`: open / closed load models without coordinated omission, latency percentiles, error rates, per-second timeline, SLO gates with a failing exit code. **Results at scale come from running it against a real deployment** | `test_loadtest` |
| Compute intelligence | Implemented | `mlpilot.mci`: stage profiler with bottleneck advice; a computation cache (functions and unchanged pipeline prefixes); memory, OOM-risk, batch-size, time and cost estimates measured on samples and real training steps; goal plans from pilot learning curves, executed and compared with the prediction | `test_mci` |
| ZeroGPU (data larger than RAM) | Implemented | `mlpilot.zerogpu` / `MLPilot.Engine`: resource and data profilers (footers, sketches), an execution planner with pilots and a calibrated memory model, streaming / out-of-core (XGBoost external memory) / in-memory-sample / distributed execution under a memory governor, checkpoints and resume, never-silent algorithm substitution, data reduction (pruning, pushdown, dedupe, incremental aggregation), Rust sketches, the 100GB Challenge harness, CLI and console page | `test_zerogpu`, `test_zerogpu_hub` |
| AutoBI (dashboards & AI BI) | Implemented | `mlpilot.autobi`: a semantic model (roles, business meanings, shared KPI definitions), scored chart recommendations, validated JSON query specs run in Polars (never SQL text; allow-lists, row caps, mandatory row filters), Ask MLPilot AI (rules, or Claude on the schema only, validated, with fallback), dashboards with versions, sharing, favourites, folders, alert rules and auto refresh, insights, forecasts and anomalies, reports from templates, prompts or dashboards (HTML / Excel / PDF, scheduled), model performance dashboards; five console views | `test_autobi`, `test_autobi_hub` |
| Cost & business intelligence (Hub) | Implemented | Intelligent Execution (plan a goal, run a plan as a job, predicted vs actual); training estimates; cost by project, user, experiment, cluster and job type; idle and over-sized clusters; model value per day from the confusion matrix and live precision / recall; break-even retraining advice; duplicate-run detection, parameter importance, environment diffs | `test_intelligence` |
| Reproducibility | Implemented | run manifests (versions, seed, data fingerprint), dataset versions with lineage, one-click reproduce, training-job retrain | `test_orchestration`, `test_command_center`, `test_data_versions_and_feature_store`, `test_compute_workers` |
| Reliability | Implemented | fault injection, crash-safe resume, stale-lock recovery, every public function and CLI command tested | `test_fault_injection`, `test_api_surface`, `test_steps_functions` |

## How this page is kept honest

* Every module imports, every `__all__` name exists and every CLI command answers `--help`
  (`test_api_surface`).
* Every function in `mlpilot.steps` and the interactive cleaning flow are tested with the behaviour
  they promise (`test_steps_functions`, `test_legacy_cleaning`).
* Every KPI, rule and recipe in every industry pack is executed in CI (`test_domains`).
* The seven example notebooks are executed before each release (`scripts/build_example_notebooks.py --execute`).
* Every test file cited on this page or in the enterprise gap audit exists, and the table below matches the collected
  suite (`scripts/feature_evidence.py --check` in CI).

## Evidence: tests per file

<!-- evidence:start -->
*Generated by `scripts/feature_evidence.py` from the test sources: **645 test functions** in **64 files** (pytest runs more cases: a parametrized function runs once per case). CI runs it with `--check`.*

| Test file | Test functions |
|---|---:|
| `test_advanced` | 13 |
| `test_api_surface` | 5 |
| `test_audio_engine` | 24 |
| `test_autobi` | 27 |
| `test_autobi_hub` | 6 |
| `test_automl` | 14 |
| `test_aws_deploy` | 2 |
| `test_backup` | 4 |
| `test_bigdata` | 26 |
| `test_cicd` | 3 |
| `test_cleaners` | 20 |
| `test_command_center` | 5 |
| `test_compute_workers` | 7 |
| `test_console` | 13 |
| `test_core` | 21 |
| `test_data_versions_and_feature_store` | 7 |
| `test_deploy` | 8 |
| `test_dl` | 9 |
| `test_docker_stacks` | 8 |
| `test_domains` | 10 |
| `test_engines` | 9 |
| `test_environments` | 4 |
| `test_evaluation` | 18 |
| `test_fault_injection` | 5 |
| `test_features` | 22 |
| `test_hub` | 6 |
| `test_hub_tenancy` | 3 |
| `test_incidents` | 4 |
| `test_ingestion` | 15 |
| `test_insights` | 6 |
| `test_intelligence` | 10 |
| `test_label_free_monitoring` | 5 |
| `test_labeling` | 3 |
| `test_legacy_cleaning` | 10 |
| `test_lineage_and_catalogs` | 5 |
| `test_loadtest` | 3 |
| `test_mci` | 13 |
| `test_mci_allocate` | 13 |
| `test_media` | 8 |
| `test_model_governance` | 3 |
| `test_model_privacy` | 3 |
| `test_model_security` | 6 |
| `test_monitoring` | 8 |
| `test_observability` | 4 |
| `test_ops` | 13 |
| `test_orchestration` | 14 |
| `test_quality` | 24 |
| `test_quantization` | 14 |
| `test_real_integrations` | 8 |
| `test_registry` | 5 |
| `test_rename_compat` | 3 |
| `test_secretstore` | 4 |
| `test_serving_feedback_reload` | 5 |
| `test_serving_hardening` | 3 |
| `test_splitting` | 6 |
| `test_stats` | 8 |
| `test_steps_functions` | 14 |
| `test_supply_chain` | 4 |
| `test_text_multilingual` | 31 |
| `test_vision` | 19 |
| `test_vision_engine` | 35 |
| `test_workspace_studio` | 3 |
| `test_zerogpu` | 13 |
| `test_zerogpu_hub` | 1 |
<!-- evidence:end -->
