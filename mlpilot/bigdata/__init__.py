"""MLPilot Distributed Data Science Engine: from a laptop-sized dataset to multi-terabyte workloads.

Principle: never load an entire dataset into RAM. A dataset is a collection of files, partitions and
record batches; work is streamed, chunked, partitioned across workers and checkpointed.

    import mlpilot
    ds = mlpilot.bigdata.load("s3://company-data/events/")                 # BigDataset: files, schema, partitions
    pipe = mlpilot.bigdata.AutoPipeline(execution="auto", memory_limit="8GB", workers="auto")
    print(pipe.analyze(ds).summary())                                       # plan + streaming profile / media scan
    job = mlpilot.bigdata.Job("clean", ds, clean_fn, "s3://lake/events_clean/")
    job.run()                                                               # checkpointed, retried, resumable

Systems
-------
storage / dataset   Storage (local, S3, GCS, Azure, HTTP), BigDataset: streaming batches with projection and
                    predicate pushdown, adaptive partitions, schema inference and evolution, row counts from
                    footers, streaming profile (mergeable sketches), SQL (DuckDB / Polars), partitioned Parquet
                    rewrite, incremental (new / changed files), Delta / Iceberg tables, SQL cursors, Avro
memory              resources, MemoryBudget (dataset / worker / task), AdaptiveBatcher, SpillStore (Arrow IPC,
                    memory-mapped), BoundedQueue (backpressure), memory_guard (out-of-memory protection)
planner             plan(): local / Dask / Ray / Spark, workers, partition and batch sizes, GPU, time and cost estimates
executor            Executor.create("local" | "dask" | "ray" | "spark"): parallel tasks, retries, timeouts, backpressure
jobs                Job: job manifest, idempotent checkpoints, resume, dead-letter queue, validation gates,
                    partial-failure policy, cancellation, audit log
pipelines           transform / fit_on_sample / aggregate / join (tabular), process_media (image, audio, video,
                    text), build_index, multimodal_join, FeatureCache
training            IncrementalTrainer (online / out-of-core), distributed_cv, distributed_search, predict_dataset,
                    shard_dataset, torchrun_command, train_lightgbm_dask
catalog             Catalog: versions, snapshots, diff, lineage, permissions, quality, lifecycle policies
governance          encrypt_file / decrypt_file, PIIMasker, TenantQuota, Policy, apply_lifecycle, require_tls
observability       JobMonitor: metrics, Prometheus, OpenTelemetry, HTML job dashboard, cost per GB
workflow            Workflow: DAGs, dynamic tasks, resources, priorities, retries, cancellation, schedules,
                    versioning, cost limits, Airflow and Argo export
deployment          render_kubernetes (control plane + Dask / Ray CPU and GPU worker pools), aws_reference
benchmark           generate, run_benchmark (time, peak RAM, throughput, scaling, recovery, correctness), checksum
"""

from .auto import AutoPipeline, BigDataReport, load
from .benchmark import checksum, generate, run_benchmark
from .catalog import Catalog
from .dataset import BigDataset, ColumnSketch, Partition, open_dataset
from .deployment import aws_reference, render_kubernetes
from .executor import DaskExecutor, Executor, LocalExecutor, RayExecutor, SparkExecutor, TaskError, run_partitions
from .governance import (PIIMasker, Policy, QuotaExceeded, Rule, TenantQuota, apply_lifecycle, decrypt_file, encrypt_file,
                         generate_key, pii_masker, require_tls)
from .jobs import Job, JobFailed, JobReport, ValidationError, job_output, resume
from .memory import (AdaptiveBatcher, BoundedQueue, MemoryBudget, MemoryBudgetExceeded, SpillStore, format_size,
                     memory_guard, parse_size, resources)
from .observability import JobMonitor
from .pipelines import (FeatureCache, aggregate, audio_item, build_index, fit_on_sample, image_item, join, multimodal_join,
                        process_media, text_item, transform, video_item)
from .planner import ExecutionPlan, available_backends, plan
from .storage import FileInfo, Storage, iter_sql, read_avro_batches, read_lake_table
from .training import (IncrementalTrainer, distributed_cv, distributed_search, predict_dataset, shard_dataset, torchrun_command,
                       train_lightgbm_dask)
from .workflow import Workflow

__all__ = [n for n in dir() if not n.startswith("_")]
