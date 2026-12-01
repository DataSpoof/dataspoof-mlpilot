# Big data & distributed execution

`mlpilot.bigdata` runs MLPilot on datasets that don't fit in memory, from a laptop up to a cluster.
Its rule is that a dataset is never loaded into RAM whole. A dataset is a set of files, partitions and
record batches. Work is streamed, split into partitions, spread over workers and checkpointed, so a
failed job resumes where it stopped.

```bash
pip install "dataspoof-mlpilot[bigdata]"       # streaming, jobs, DuckDB SQL, catalog, encryption
pip install "dataspoof-mlpilot[distributed]"   # + Dask, Ray, Optuna, Prometheus
pip install "dataspoof-mlpilot[spark]"         # + PySpark (needs Java)
pip install "dataspoof-mlpilot[lake]"          # + Delta, Iceberg, Avro, S3 / GCS / Azure, croniter
```

```python
import mlpilot

ds = mlpilot.bigdata.load("s3://company-data/events/")     # folder, glob or bucket prefix
pipe = mlpilot.bigdata.AutoPipeline(execution="auto", memory_limit="8GB", workers="auto")
report = pipe.analyze(ds)       # execution plan + streaming profile (or a distributed media scan)
print(report.summary())

job = mlpilot.bigdata.Job("clean", ds, clean_fn, "s3://lake/events_clean/")
job.run()                       # checkpointed, retried, resumable
```

!!! note "What has been verified"
    The test suite and the benchmark below run on small data, from megabytes to tens of megabytes, on
    one machine with the local, Dask (local cluster) and Ray back-ends. The design scales by adding
    partitions and workers. Spark, object stores, Kubernetes and terabyte-scale runs have **not** been
    tested here. Use `run_benchmark` to measure them on your own infrastructure before relying on a
    size claim.

## 1. Datasets: streaming ingestion

`load(uri)` returns a `BigDataset`. It lists files without reading them, so opening a bucket with a
million files costs one listing.

| Capability | API |
|---|---|
| Storage | Local disks, S3, GCS, Azure Blob / ADLS and HTTP through fsspec (`Storage`, `storage_options=`) |
| Formats | Parquet (preferred), Arrow IPC, CSV, NDJSON, Avro, plus image / audio / video / text files as references |
| Schema | Unified across files (a column added later reads as nulls in older files); `schema_evolution()` shows when columns appear or change type |
| Hive partitions | `month=2026-01/…` folders become columns, and filters on them prune whole files |
| Row counts | `count_rows()` reads Parquet footers only |
| Partitions | `partitions("128MB")` groups small files and splits big Parquet files by row group |
| Streaming | `batches(columns=, filter=, memory_budget=)` with projection and predicate pushdown; batch size adapts to bytes per row |
| SQL | `sql("select …")` with DuckDB (out-of-core), else Polars' streaming SQL |
| Profile | `profile()` in one pass with mergeable sketches: counts, nulls, min / max, mean / std (Welford / Chan), approximate distinct (KMV), top values |
| Sample | `sample(n)`: a uniform reservoir sample in one pass |
| Rewrite | `to_parquet(out, partition_by=[…])`: streaming, hive-partitioned, ZSTD |
| Incremental | `new_files(state)` / `commit_files(state)` process only new or changed files |
| Lake tables | `read_lake_table(uri, format="delta" \| "iceberg")`, `iter_sql(url, query)` cursors, `read_avro_batches` |

```python
ds.batches(columns=["id", "amount"], filter={"month": "2026-03", "amount": (">", 100)})
```

## 2. Memory intelligence

| Piece | What it does |
|---|---|
| `resources()` | CPUs, total and available RAM, GPUs (torch or `nvidia-smi`) |
| `MemoryBudget` | Dataset, worker and task budgets from `memory_limit` and `workers` |
| `AdaptiveBatcher` | Shrinks or grows batch rows from measured bytes per row |
| `SpillStore` | Spills intermediate tables to Arrow IPC on disk and reads them back memory-mapped |
| `BoundedQueue` | Backpressure: producers block when consumers fall behind |
| `memory_guard(limit)` | Raises `MemoryBudgetExceeded` before the OS kills the process |

## 3. Execution planner and back-ends

`plan(dataset, operation=…)` chooses the back-end, worker count, partition and batch sizes, CPU or GPU,
and spill. It also estimates time and cost, and explains each choice.

| Back-end | When it is chosen | Notes |
|---|---|---|
| `local` | The decoded data fits the memory budget | Threads or processes, backpressure, per-task timeouts |
| `dask` | Larger than memory, tabular | Local cluster, or `DASK_SCHEDULER_ADDRESS` |
| `ray` | GPU work and media decoding | `RAY_ADDRESS`; `num_gpus` / `num_cpus` per task |
| `spark` | Very large tabular data, when PySpark is present | RDD tasks |

`Executor.create(name)` gives the same `imap` interface on every back-end, with retries and backoff.

## 4. Jobs: fault tolerance and the job manifest

```python
job = mlpilot.bigdata.Job("enrich", ds, enrich_fn, "s3://lake/enriched/",
                          backend="auto", partition_size="256MB", retries=2,
                          on_error="dead_letter", gates=[lambda df: df["amount"].null_count() == 0])
report = job.run()      # rerun after a crash: completed partitions are skipped
```

- **Job manifest** (`_job/manifest.json`): dataset fingerprint and version, input file fingerprints,
  partitions, config, function name, library versions (plus git commit), models, completed and failed
  partitions, and checkpoint locations.
- **Idempotent output:** each partition is written atomically as `part-<id>.parquet`. Reruns skip
  finished partitions. If an input file changes, only partitions that read it run again.
- **Dead-letter queue:** a failing partition is bisected down to the bad rows. Those rows go to
  `_job/dead_letter/` and the rest of the partition is kept.
- **Validation gates:** checks on each output partition. A failed gate fails that partition.
- **Partial failure policy:** `max_failed_fraction=` (default 0) sets how many partitions may fail
  before the job is marked failed.
- **Cancel, status and audit:** `Job.cancel(out)` and `Job.status(out)`. `Job.events(out)` is an
  append-only audit log of who ran what, when, and how it ended.
- **Quotas:** `tenant=`, `quota=TenantQuota(...)`.

## 5. Distributed pipelines and feature engineering

| Function | Purpose |
|---|---|
| `transform(ds, fn_or_pipeline, out, cache=…)` | Apply a function or a fitted MLPilot pipeline to every partition |
| `fit_on_sample(ds, pipeline, n=…)` | Fit statistics on a uniform sample, then apply everywhere |
| `aggregate(ds, by=, columns=)` | Exact grouped count / sum / mean / std / min / max from mergeable partial aggregates (no shuffle) |
| `join(left, right, on=)` | DuckDB with a memory limit (spills), else the Polars streaming engine |
| `process_media(ds, out)` | Image / audio / video / text items processed on the workers, with errors captured per file |
| `build_index(out)` | Nearest-neighbour search over embeddings |
| `multimodal_join(tables, on=)` | Join per-modality feature tables lazily |
| `FeatureCache(uri)` | Content-addressed feature cache: the same input, config and function reuse the stored result |

## 6. Training at scale

- `IncrementalTrainer` streams batches into `partial_fit` models, with a scaler, holdout, early
  stopping and checkpoints.
- `distributed_cv` and `distributed_search` (Optuna ask / tell) run folds or trials on any back-end.
- `predict_dataset(model, ds, out)` runs batch inference as a checkpointed job.
- `shard_dataset(ds, rank, world_size)` and `torchrun_command(...)` support PyTorch DDP.
- `train_lightgbm_dask(...)` trains LightGBM on Dask.

## 7. Catalog, lineage and governance

```python
cat = mlpilot.bigdata.Catalog("postgresql://…")          # or a SQLite file
cat.register("events", ds, owner="data-eng", tags=["sales"])    # new version only when the data changed
cat.snapshot("events", version=3)                        # time travel to that version's files
cat.add_lineage("events_clean", inputs=["events"], job="clean")
cat.grant("events", "analyst", "read"); cat.require("analyst", "events", "write")   # PermissionError
```

| Governance | API |
|---|---|
| Encryption at rest | `encrypt_file` / `decrypt_file`: AES-256-GCM in chunks; keys come from the secret store (`env://`, `aws-sm://`, …) |
| Encryption in transit | `require_tls(storage_options)` |
| PII | `PIIMasker` (token or salted-hash modes; email, card, Aadhaar, SSN, IBAN, PAN, IP, phone) and `scan` |
| Policies | `Policy([Rule("deny", "export", tags=("pii",))])`, where deny overrides allow, with conditions |
| Quotas | `TenantQuota`: bytes per job, workers, jobs per day |
| Lifecycle | `cat.set_policy(retention_days=, tier_after_days=, keep_versions=)` and `apply_lifecycle` (dry run by default) |

## 8. Observability

`JobMonitor` records throughput, per-partition durations, skew, worker imbalance, CPU and RAM samples,
and cost per GB. It exports Prometheus text (`serve_prometheus`, `push_prometheus`) and OpenTelemetry
spans when installed, and writes a self-contained HTML dashboard (`dashboard(path)`).

```python
mon = mlpilot.bigdata.JobMonitor("enrich", cost_per_core_hour=0.05)
mlpilot.bigdata.Job("enrich", ds, fn, out, monitor=mon).run()
mon.dashboard("enrich.html")
```

## 9. Workflows

```python
wf = mlpilot.bigdata.Workflow("daily", max_cost=100, resources={"cpu": 8, "gpu": 2})   # the resource pool
wf.task("ingest", ingest, priority=5)
wf.map("embed", embed_one, over=lambda r: r["ingest"]["parts"], after=["ingest"], resources={"gpu": 1})
wf.task("report", report, after=["embed"], retries=3)
wf.run("runs/2026-12-01", workers=8)        # resumable; state.json + events.jsonl
wf.to_airflow("dags/daily.py"); wf.to_argo("argo/daily.yaml")
```

Workflows support dynamic fan-out, resource pools, priorities, retries, cancellation, cost limits,
cron schedules (`next_runs`) and a content hash for versioning.

## 10. Deployment: control plane and data plane

`render_kubernetes(out_dir, engine="dask" | "ray", gpu_workers=…, tenant=…)` writes Kubernetes YAML:

- the namespace and a service account (IRSA-ready);
- the control-plane API with an HPA;
- the Dask scheduler with CPU and GPU worker pools, or a KubeRay `RayCluster`;
- a NetworkPolicy, a ResourceQuota and a kustomization.

`aws_reference()` describes the reference AWS layout: EKS, S3, RDS for the catalog, SQS or Redis,
KMS, IAM, CloudWatch and spot GPU nodes.

## 11. Benchmarks

```python
mlpilot.bigdata.generate("bench/10gb", size="10GB")      # seeded synthetic data (tabular, csv, text, images, audio)
mlpilot.bigdata.run_benchmark("bench/10gb", backends=("local", "dask", "ray"), workers=(4, 8, 16),
                              inject_failure=True, cost_per_core_hour=0.05)
```

Each run records:

- execution time and rows per second;
- peak RAM and CPU use;
- storage throughput (GB/s);
- scaling efficiency;
- recovery time after an injected worker failure;
- cost per GB;
- correctness against a single-node reference (an order-independent checksum).
