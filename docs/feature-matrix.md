# Verified feature matrix

What MLPilot does today, and the evidence for each claim: the test files that exercise it
(`tests/`), all run in CI. **Implemented** means tested end to end; **Partial** names what is
missing; **Not built** is listed so nobody has to guess. *Last updated: 2.4.0.*

## By data type

| Data type | Ingest | Quality audit | Processing / features | Training | Inference & deployment | Monitoring | Evidence |
|---|---|---|---|---|---|---|---|
| Tabular | CSV, TSV, Parquet, JSON / NDJSON, Excel, Arrow, Avro, SQL, Snowflake, BigQuery, REST, S3 / GCS / Azure | quality score, contracts, schema drift, observability | 79 pipeline steps, feature pipelines, leakage checks, domain recipes | AutoML (classification, regression, clustering, forecasting, anomaly, uplift) | REST / WSGI / ASGI, Docker, SageMaker, ONNX, batch, Spark / Ray / Dask scoring | drift, performance, label-free estimates, incidents | `test_ingestion`, `test_quality`, `test_cleaners`, `test_steps_functions`, `test_features`, `test_automl`, `test_deploy`, `test_monitoring`, `test_engines` |
| Text | a column, a folder of `.txt` | empty / short / duplicate texts, imbalance | cleaning steps, language detection, spelling, profanity, PII masking, TF-IDF + SVD or sentence embeddings | AutoML on embeddings | same as tabular | drift on embedding features | `test_steps_functions`, `test_engines`, `test_legacy_cleaning` |
| Image | folders, globs, lists | corrupt, duplicates, tiny, dark, blurry, conditions (fog, rain, low light …), faces, plates | preprocessing, augmentation, colour / edge / texture features, anonymisation | AutoML on features | same as tabular | condition benchmark | `test_media`, `test_vision`, `test_engines` |
| Audio | WAV (built in), FLAC / OGG / MP3 | silent, clipped, short, DC offset, mixed rates | resample, trim, normalise, MFCC / spectral features | AutoML on features | same as tabular | drift on features | `test_media`, `test_engines` |
| Video | MP4, MOV, AVI, MKV, WebM … | unreadable, empty, short, low resolution, frozen, dark, duplicates, mixed frame rates | frame sampling (uniform / per second / per scene), scene cuts, optical-flow motion, frame extraction | AutoML on features | same as tabular | drift on features | `test_engines` |
| Multimodal | one table of values, text and media paths | per-modality coverage, missing files | per-column engines, early fusion, missing-modality indicators | AutoML on fused features | same as tabular | modality importance | `test_engines` |

**Not built (any modality):** deep-learning training on raw pixels / waveforms / frames (CNNs, ViTs,
audio or video transformers), speech recognition and diarisation, object detection and tracking
models, action recognition, transformer fine-tuning, LLM fine-tuning, RAG pipelines and LLM
evaluation. The engines are designed so these can arrive as plugins (`mlpilot.engines` entry points).

## By platform capability

| Capability | Status | What exists | Evidence |
|---|---|---|---|
| Modular installation | Implemented | lean core; per-capability slim distributions; lazy imports; `mlpilot engines` / `mlpilot install` | `test_engines`, `test_api_surface` |
| Engine contract & plugins | Implemented | `ModalityEngine`, `EnginePipeline`, `EngineResult`; entry-point discovery | `test_engines` |
| Domain intelligence | Implemented | 25 industry packs (419 concepts, 208 KPIs, 106 rules, 114 recipes, 131 use cases) + 749 glossary terms; detection, mapping with confirmation, KPIs, rules, recipes, use cases; company packs | `test_domains` |
| Autonomous workflow | Implemented | goal from YAML / text (rules + optional Claude), planner over registered tools, gates, approvals (four-eyes), resume, budgets, manifests | `test_orchestration`, `test_domains`, `test_command_center` |
| Experiment tracking & registry | Implemented | tracker, registry with stages / approvals / risk / retirement, MLflow export | `test_registry`, `test_model_governance`, `test_real_integrations` |
| Deployment strategies | Partial | REST / Docker / SageMaker blue-green; Command Center records canary / shadow / blue-green with promotion and rollback; **no Kubernetes operator or Helm chart** | `test_deploy`, `test_aws_deploy`, `test_command_center` |
| Monitoring & incidents | Implemented | data / prediction drift, performance, label-free estimation, root-cause diagnosis, incident log, observability | `test_monitoring`, `test_label_free_monitoring`, `test_incidents`, `test_observability` |
| Governance & security | Implemented | RBAC, OIDC SSO, OPA, tenancy and quotas, policy engine, risk classification, tamper-evident audit, signing, SBOM, model scanning, secrets backends, backups / DR drills | `test_hub`, `test_hub_tenancy`, `test_command_center`, `test_supply_chain`, `test_secretstore`, `test_backup` |
| Privacy | Implemented | PII masking, membership-inference gate, monitor baselines that hold no raw rows | `test_model_privacy`, `test_legacy_cleaning`, `test_monitoring` |
| Integrations | Partial | MLflow, DVC, Feast, Evidently, Airflow, Prefect, Dagster, AWS (Glue, SageMaker), Azure Data Factory, Snowflake, BigQuery, Spark / Ray / Dask scoring; **not built: Weights & Biases, vector databases, Databricks-native jobs** | `test_real_integrations`, `test_lineage_and_catalogs`, `test_docker_stacks` |
| Command Center (web) | Implemented | 12 screens over the Hub API: dashboard, AutoPilot, projects, Data Studio, datasets (versions, impact analysis), workflow builder, experiments, registry, deployments, monitoring, governance, settings | `test_command_center`, `test_hub` |
| Reproducibility | Implemented | run manifests (versions, seed, data fingerprint), dataset versions with lineage, one-click reproduce | `test_orchestration`, `test_command_center`, `test_data_versions_and_feature_store` |
| Reliability | Implemented | fault injection, crash-safe resume, stale-lock recovery, every public function and CLI command tested | `test_fault_injection`, `test_api_surface`, `test_steps_functions` |

## How this page is kept honest

* Every module imports, every `__all__` name exists and every CLI command answers `--help`
  (`test_api_surface`).
* Every function in `mlpilot.steps` and the interactive cleaning flow are tested with the behaviour
  they promise (`test_steps_functions`, `test_legacy_cleaning`).
* Every KPI, rule and recipe in every industry pack is executed in CI (`test_domains`).
* The seven example notebooks are executed before each release (`scripts/build_example_notebooks.py --execute`).
