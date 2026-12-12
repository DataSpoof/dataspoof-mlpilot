# ZeroGPU: data larger than RAM, on a CPU

ZeroGPU trains models and runs analytics on datasets larger than the machine's memory, without a GPU.
It never loads a whole file. The **Adaptive Compute Engine** measures the machine and the data, then
compares every way the job could run: in memory, streaming, out-of-core on SSD, or spread over worker
processes. It picks the cheapest plan that keeps the quality you asked for, and stays within your
memory and disk limits while it runs.

```python
from mlpilot import MLPilot

engine = MLPilot.Engine(
    execution="adaptive",      # or zerogpu | hybrid | distributed | streaming | out_of_core | in_memory
    max_memory="4GB",          # the whole process, libraries included
    max_disk="100GB",          # temporary SSD for spills and external-memory pages
    accelerator="cpu",         # cpu | gpu | auto (a GPU is only used by the Hybrid plans)
    workers=4,
)

plans = engine.plan("transactions/", target="is_fraud")
print(plans.summary())         # the eight answers, every plan compared, the recommendation

result = engine.fit(data="transactions/", target="is_fraud")
print(result.summary())        # metrics, runtime, peak RAM, disk read / written, cost, predicted vs actual
result.model.save("fraud-model")
engine.predict(result, "new-transactions/", output="scores.parquet", keep=["transaction_id"])
```

!!! note "Install"
    ZeroGPU ships with the tabular install (`pip install dataspoof-mlpilot`). XGBoost external memory needs
    `xgboost>=2`. The MLP plans need PyTorch (CPU build). The duplicate filters and sketches run in the Rust
    core, and fall back to NumPy when it isn't built.

## What the engine decides

`engine.plan()` answers eight questions before any training. Each answer is measured on this machine, or
read from file metadata, never assumed:

| # | Question | How it is answered |
|---|---|---|
| 1 | How large is the dataset? | Parquet footers (rows, row groups, per-column bytes), never a full read. Other formats are sampled and extrapolated. |
| 2 | How much RAM is available? | Free RAM, and your budget minus this process's measured runtime (Python and libraries). |
| 3 | How many CPU cores? | Logical and physical cores, capped by `workers`. |
| 4 | Is SSD available? | Free space and a measured 64 MB write/read on the spill directory. |
| 5 | Which algorithms can train incrementally? | Each algorithm's family: incremental, external memory or in memory. |
| 6 | Which operations must spill to disk? | XGBoost pages, DuckDB sorts and joins, exact dedupe. |
| 7 | Which columns and rows can be skipped? | Identifiers, constants, mostly-null columns; row groups ruled out by the filter's min/max statistics. |
| 8 | What is the lowest-cost strategy that keeps the quality? | Pilots on samples, learning curves, then cost at your objective's tolerance. |

## How it works

```
resource profiler ─┐
                   ├─► execution planner ─► streaming   (incremental learners, one batch at a time)
data profiler ─────┘        │               out-of-core (XGBoost external memory on SSD)
  footers, sketches,        │               in-memory   (all rows, or the largest sample that fits)
  column roles              │               distributed (worker processes, parameter averaging)
                            ▼
                     pilots on samples ─► model, metrics, runtime, peak RAM, disk, cost
```

* **Resource profiler** (`resource_profile`): RAM, cores, SSD free space and speed, and GPUs. `nvidia-smi` is
  used for the GPU check, so PyTorch isn't imported just to look.
* **Data profiler** (`profile_data`) has three levels. `metadata` reads footers only. `sample` reads random
  row groups. `full` makes one pass with mergeable sketches, optionally in worker processes: HyperLogLog
  distinct counts, KLL quantiles, Welford mean and variance, top-k values and a Bloom-filter duplicate count.
  Memory stays a few MB per column however big the data is. Each column gets a role: identifier, constant,
  mostly null, boolean, datetime, numeric, text, categorical or high-cardinality.
* **Streaming featurizer**: the encoding is learned once from the profile. It covers median imputation,
  clipping, scaling, one-hot for small vocabularies, and the signed hashing trick for high-cardinality
  columns. So batch 1 and batch 10,000 are encoded identically, and the width is known before any data is
  read. Hashes are stable FNV-1a, so a saved model encodes the same way on any machine or version.
* **Planner** (`build_plans`) runs each candidate algorithm on three sample sizes in a separate short-lived
  process, so the training process isn't inflated by pilots. It fits a learning curve, capped at the gain
  seen on the last doubling, and estimates each plan's peak RAM, temporary SSD, runtime and cost.
* **Engine** (`Engine.fit`) runs the chosen plan:
    * A memory governor samples the process's RSS and halves the batch size at 85 % of the limit.
    * A checkpoint is written before stopping at 100 %.
    * Disk use is metered.
    * The holdout is a stable hash of each row, so it's the same rows on every pass, every resume and every machine.

## Execution modes

| Mode | Family | Used for | Memory |
|---|---|---|---|
| **ZeroGPU** (`zerogpu`) | streaming, out-of-core, in-memory sample | the default on a CPU with limited RAM | one batch + model + holdout |
| **Hybrid** (`hybrid`) | the same plans with CUDA where an algorithm benefits | XGBoost and MLPs when a GPU is present | as ZeroGPU, model on the GPU |
| **Distributed** (`distributed`) | data-parallel worker processes or a Dask cluster (`cluster="tcp://..."`) | more cores or machines | one batch per worker, plus each worker's runtime |

`execution="adaptive"` considers all of them. The others restrict the choice (`in_memory`, `streaming` and
`out_of_core` force one).

!!! warning "Distributed mode starts processes"
    Local distributed training uses worker processes. On Windows and macOS (spawn), scripts that call
    `engine.fit` must use `if __name__ == "__main__":`. Each worker is a Python process of its own (about
    220 MB before data), and the planner counts that against `max_memory`.

## Algorithms

| Algorithm | Family | Memory grows with | Notes |
|---|---|---|---|
| `sgd_logistic`, `sgd_linear` | incremental | features | several passes, early stopping on the holdout |
| `naive_bayes` | incremental | features × classes | exact in one pass; worker results merge exactly |
| `mlp` | incremental (PyTorch) | features | mini-batch; CUDA in Hybrid plans |
| `kmeans` (mini-batch), `pca` (incremental) | incremental | features | unsupervised |
| `anomaly` | reservoir / window | reservoir size | isolation forest on a bounded sample, scores every row |
| `xgboost_external` | external memory | rows (gradients only) | quantised pages on SSD; checkpoints every 10 rounds |
| `xgboost`, `hist_gbm`, `random_forest` | in memory | rows × features | all rows if they fit, otherwise the largest sample that does |

## Algorithm substitution is never silent

If you ask for an algorithm that can't fit, `fit` raises `SubstitutionRequired` and does nothing else. For
example, a 100-tree random forest on 2 billion rows in 8 GB. The proposal lists each alternative with its
expected quality next to the requested one (measured on the same pilot), its peak RAM, runtime and temporary
SSD. You then approve one, and the approver and the time are recorded on the result:

```python
from mlpilot.zerogpu import SubstitutionRequired

try:
    engine.fit("transactions/", "is_fraud", algorithm="random_forest")
except SubstitutionRequired as e:
    print(e.proposal.summary())        # requested vs alternatives, the trade-off for each
    result = engine.fit("transactions/", "is_fraud", algorithm="random_forest",
                        approve_substitution="xgboost_external")
```

## Data reduction

```python
from mlpilot.zerogpu import IncrementalAggregator, as_source, column_pruning, compact, predicate_pushdown

src = as_source("transactions/")
prof = engine.profile(src, "is_fraud", level="full")   # one pass, bounded memory
column_pruning(prof, src)                              # ids, constants, mostly-null columns: never read
predicate_pushdown(src, {"amount": (">", 1000)})       # row groups skipped from footer statistics
compact("landing/", "compacted/")                      # thousands of small files -> ~256 MB Parquet files
engine.dedupe("transactions/", "unique.parquet")       # exact (DuckDB, spills) or Bloom filter
engine.aggregate("transactions/", ["merchant_id"], {"amount": ["sum", "mean"], "*": ["count"]})
engine.sql("SELECT channel, avg(amount) FROM data GROUP BY 1", "transactions/")
agg = IncrementalAggregator("state/", by=["merchant_id"], sums=["amount"])
agg.update("transactions/")                            # only new or changed files are read
```

## Recovery

Streaming and distributed training checkpoint every `checkpoint_every` batches (20), but not more often than every
`checkpoint_seconds` (30 s): a checkpoint holds the holdout too, so with small batches the time floor keeps the SSD
writes down while a crash still loses at most about 30 s of work. XGBoost external memory
checkpoints every 10 boosting rounds. After a crash, or after a memory-budget stop (which saves a checkpoint
first), `fit(..., resume=True)` continues from the last checkpoint. The checkpoint holds the rows already
read, the holdout, the duplicate filter's state and the model. A resumed run reads the remaining rows only
and gives the same holdout as an uninterrupted one.

## Command line

```bash
mlpilot zerogpu resources --max-memory 4GB
mlpilot zerogpu profile transactions/ --target is_fraud --level full
mlpilot zerogpu plan transactions/ --target is_fraud --max-memory 4GB --max-disk 100GB --workers 4
mlpilot zerogpu fit transactions/ --target is_fraud --max-memory 4GB --out fraud-model --report run.json
mlpilot zerogpu predict fraud-model new-transactions/ --out scores.parquet --keep transaction_id
mlpilot zerogpu dedupe transactions/ --out unique.parquet
mlpilot zerogpu sql "SELECT count(*) FROM data WHERE is_fraud" transactions/
```

`fit` exits with code 2 when a substitution needs approval (re-run with `--approve ALGORITHM`), and with
code 3 when no plan fits the budget.

## In the Hub and console

The console's **Compute → ZeroGPU** page uses three Hub endpoints:

* It plans a registered dataset under a budget (`POST /api/workspaces/{ws}/zerogpu/plans`).
* It shows the eight answers and the plan comparison, asks for approval when a substitution is needed, and
  trains the plan you pick (`POST /api/compute/jobs/{id}/zerogpu-fit`).
* It shows predicted vs actual (RAM, runtime, quality, cost) for every run.

Datasets registered by URI are streamed from their files.

## When is a GPU needed?

| Workload | GPU? |
|---|---|
| 100 GB CSV / Parquet processing | usually no |
| Data profiling and EDA | usually no |
| Feature engineering | usually no |
| SQL analytics and aggregations | usually no |
| Classical ML (linear, naive Bayes, k-means, PCA) | usually no |
| Large-scale gradient boosting | depends on data size and implementation (helps above ~10 M rows) |
| Small neural networks on tables | CPU is possible |
| Large vision model training | strongly recommended |
| Large LLM training | strongly recommended |

## The MLPilot 100GB Challenge

`mlpilot zerogpu challenge` generates synthetic card transactions with a learnable fraud signal, a
high-cardinality merchant id and injected duplicates. It runs the same workloads with MLPilot, pandas,
Polars and DuckDB, each in a fresh process under the same memory limit. A watchdog kills any process that
goes over. The workloads are profile, aggregate, dedupe, train, score, and crash-and-resume.

Each run records:

* peak RAM, runtime and throughput;
* SSD read and write;
* AUC on a holdout;
* cost at list prices;
* failures, with the point at which they happened.

```bash
mlpilot zerogpu challenge generate --size 10GB --out tx10
mlpilot zerogpu challenge run --data tx10 --memory 4GB --workers 4 --out results-10gb
```

`REPORT.md` lists every run, including the failures. Matrix rows that weren't run are marked "not run";
nothing is claimed without a result file. The results measured so far, and the hardware they were measured
on, are in [ZeroGPU benchmark](../benchmarks/zerogpu.md).

## Limits (honest)

* Quality projections come from pilots on samples. They are estimates with a stated basis, and the result
  shows predicted vs actual.
* The memory model is calibrated on measured runs (allocator caching included), and the governor enforces
  the limit at run time. Peak RAM can still differ by tens of MB from the estimate.
* CSV without row groups is sampled by whole files. Convert large CSVs to Parquet for random-block sampling
  and predicate pushdown.
* Distributed mode averages model parameters after every pass. That is exact for naive Bayes and close to
  single-process quality for linear models and MLPs. Tree ensembles aren't distributed this way: use XGBoost
  external memory.
