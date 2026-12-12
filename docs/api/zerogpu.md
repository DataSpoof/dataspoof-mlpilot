# ZeroGPU (Adaptive Compute Engine): API reference

Generated from the source docstrings. For a task-oriented introduction, read the [ZeroGPU (Adaptive Compute Engine) guide](../guide/zerogpu.md).

**On this page:**

- [`mlpilot.zerogpu`](#mlpilotzerogpu): `MLPilot`
- [`mlpilot.zerogpu.algorithms`](#mlpilotzerogpualgorithms): `Learner`, `merge_learners`, `AlgorithmSpec`, `get_algorithm`, `algorithms_for`
- [`mlpilot.zerogpu.challenge`](#mlpilotzerogpuchallenge): `generate_transactions`, `run_challenge`, `render_report`
- [`mlpilot.zerogpu.cli`](#mlpilotzerogpucli): `add_parser`, `run`
- [`mlpilot.zerogpu.engine`](#mlpilotzerogpuengine): `ZeroGPUModel`, `EngineResult`, `Engine`
- [`mlpilot.zerogpu.evaluate`](#mlpilotzerogpuevaluate): `primary_metric`, `score`, `holdout_mask`, `class_weights`, `pilot`
- [`mlpilot.zerogpu.featurize`](#mlpilotzerogpufeaturize): `StreamingFeaturizer`
- [`mlpilot.zerogpu.planner`](#mlpilotzerogpuplanner): `ExecutionPlan`, `PlanSet`, `build_plans`
- [`mlpilot.zerogpu.profile`](#mlpilotzerogpuprofile): `ColumnStats`, `ColumnProfile`, `DataProfile`, `profile_data`
- [`mlpilot.zerogpu.reduction`](#mlpilotzerogpureduction): `column_pruning`, `predicate_pushdown`, `select_features`, `adaptive_sample_size`, `DedupeReport`, `dedupe`, `small_files`, `compact`, `IncrementalAggregator`
- [`mlpilot.zerogpu.resources`](#mlpilotzerogpuresources): `DiskBudgetExceeded`, `tree_rss`, `dir_size`, `ResourceProfile`, `resource_profile`, `Budget`, `MemoryGovernor`, `IOMeter`
- [`mlpilot.zerogpu.sketches`](#mlpilotzerogpusketches): `backend`, `mix64`, `hash_series`, `hash_rows`, `hash_strings`, `HyperLogLog`, `KLLQuantiles`, `BloomFilter`, `hash_buckets`
- [`mlpilot.zerogpu.source`](#mlpilotzerogpusource): `ColumnMeta`, `Source`, `as_source`
- [`mlpilot.zerogpu.substitution`](#mlpilotzerogpusubstitution): `SubstitutionRequired`, `Substitution`, `propose_substitution`

---

## `mlpilot.zerogpu`

<sub>Source: [`mlpilot/zerogpu/__init__.py`](https://github.com/DataSpoof/dataspoof-mlpilot/blob/main/mlpilot/zerogpu/__init__.py)</sub>

MLPilot ZeroGPU: large-scale data science and machine learning on commodity CPU and memory.

Analyse, clean, featurise and train on datasets larger than RAM without a dedicated GPU. The Adaptive Compute
Engine decides *how* to execute each workload with the least memory, disk and cost:

    from mlpilot import MLPilot

    engine = MLPilot.Engine(execution="adaptive", max_memory="4GB", max_disk="100GB", accelerator="cpu", workers=4)
    plans = engine.plan("transactions.parquet", target="is_fraud")
    print(plans.summary())               # the eight planning questions, candidate plans, the recommendation
    result = engine.fit(data="transactions.parquet", target="is_fraud")
    print(result.summary())              # metrics, runtime, peak RAM, disk read / written, cost, predicted vs actual

Layers

resources      resource_profile (RAM, cores, SSD free + measured speed, GPUs), Budget, MemoryGovernor, IOMeter
sketches       HyperLogLog, KLLQuantiles, BloomFilter, hashing trick (Rust core with a NumPy fallback)
source         one view over files / folders / buckets / frames; Parquet footers; block sampling
profile        profile_data: metadata -> sample -> full (mergeable sketches, multi-process); column roles
reduction      column pruning, predicate pushdown, feature selection, dedupe, incremental aggregation,
               adaptive sample size
featurize      StreamingFeaturizer: fixed-width float32 encoding learned from the profile
algorithms     incremental / external-memory / in-memory learners with memory models; parameter averaging
planner        build_plans: candidate plans (ZeroGPU, Hybrid, Distributed), pilots, runtime / RAM / SSD / cost
substitution   algorithm substitution with trade-offs and explicit approval
engine         Engine: plan, fit (in memory, streaming, out-of-core, distributed), predict, sql, aggregate, dedupe
challenge      the MLPilot 100GB Challenge benchmark harness
cli            `mlpilot zerogpu resources | profile | plan | fit | predict | dedupe | sql | challenge`

Not every workload belongs on a CPU: see `WORKLOAD_GPU_GUIDANCE`.

### class `MLPilot`

```python
class MLPilot:
```

Entry-point namespace: `from mlpilot import MLPilot; engine = MLPilot.Engine(max_memory="4GB")`.

---

## `mlpilot.zerogpu.algorithms`

<sub>Source: [`mlpilot/zerogpu/algorithms.py`](https://github.com/DataSpoof/dataspoof-mlpilot/blob/main/mlpilot/zerogpu/algorithms.py)</sub>

The algorithm catalogue: every learner the engine can run, how it runs without the whole dataset in RAM,
and a memory model the planner evaluates *before* anything is trained.

Families:

* `incremental` - trained batch by batch with `partial_fit` (one batch in RAM at a time):
  SGD logistic / linear regression, Gaussian naive Bayes, a PyTorch MLP on CPU (or GPU in hybrid mode),
  MiniBatchKMeans, IncrementalPCA, window / reservoir anomaly detection.
* `external_memory` - XGBoost with `ExtMemQuantileDMatrix`: the quantised data is paged to SSD, RAM
  holds one page plus per-row gradients.
* `in_memory` - histogram gradient boosting, random forest, exact XGBoost: the best accuracy when the
  data (or a sample of it) fits.

`mergeable` learners can be trained on several workers and combined (parameter averaging for SGD and the
MLP, exact sufficient-statistics merge for naive Bayes).

### class `Learner`

```python
class Learner:
```

Common interface. Incremental learners implement `partial_fit`; in-memory ones `fit`;
external-memory ones `fit_external`.

#### `Learner.partial_fit()`

```python
partial_fit(X, y, sample_weight=None)
```

#### `Learner.fit()`

```python
fit(X, y, sample_weight=None)
```

#### `Learner.predict()`

```python
predict(X)
```

#### `Learner.predict_proba()`

```python
predict_proba(X)
```

#### `Learner.finalize()`

```python
finalize()
```

### `merge_learners()`

```python
def merge_learners(learners: list, weights: list)
```

Combine learners trained on different shards: weighted parameter averaging (SGD, MLP) or the exact
pooled statistics (naive Bayes). Returns the first learner, updated.

### class `AlgorithmSpec`

```python
class AlgorithmSpec:
```

| Field | Type | Default |
|---|---|---|
| `name` | `str` | required |
| `label` | `str` | required |
| `tasks` | `tuple` | required |
| `family` | `str` | required |
| `gpu` | `str` | required |
| `cpu_approach` | `str` | required |
| `mergeable` | `bool` | required |
| `passes` | `int` | required |
| `memory` | `Callable` | required |
| `disk` | `Callable` | `staticmethod(lambda rows, features: 0)` |
| `factory` | `Callable \| None` | `None` |

#### `AlgorithmSpec.memory_bytes()`

```python
memory_bytes(rows: int, features: int, classes: int=2, batch_rows: int=65536) -> int
```

#### `AlgorithmSpec.disk_bytes()`

```python
disk_bytes(rows: int, features: int) -> int
```

#### `AlgorithmSpec.to_dict()`

```python
to_dict() -> dict
```

### `get_algorithm()`

```python
def get_algorithm(name: str) -> AlgorithmSpec
```

### `algorithms_for()`

```python
def algorithms_for(task: str) -> list
```

---

## `mlpilot.zerogpu.challenge`

<sub>Source: [`mlpilot/zerogpu/challenge.py`](https://github.com/DataSpoof/dataspoof-mlpilot/blob/main/mlpilot/zerogpu/challenge.py)</sub>

The MLPilot 100GB Challenge: machine learning without a GPU, measured.

Runs the same workloads on MLPilot and on baselines, each in its own process under the *same* hard memory
limit (a watchdog kills any process tree whose RSS goes over it), and records for every run: status, wall
time, CPU time, peak RAM, disk bytes read and written, throughput, model quality, cost and - for MLPilot -
failure recovery (a training run killed half-way, then resumed from its checkpoint).

    python -m mlpilot.zerogpu.challenge generate --size 10GB --out bench/data10
    python -m mlpilot.zerogpu.challenge run --data bench/data10 --memory 4GB --workers 4 --out bench/results

or `mlpilot zerogpu challenge ...`. Results are JSON plus a Markdown report that lists the hardware, the
dataset, the configuration and every number, including the runs that failed. Configurations in
:data:`MATRIX` that were not run are reported as not run: no number is extrapolated.

Workloads: `profile` (full statistics), `aggregate` (group-by), `dedupe` (write the data without
duplicates), `train` (fraud model, AUC on a holdout), `score` (batch inference to Parquet) and
`recovery`. Systems: `mlpilot`, `pandas`, `polars` (eager), `duckdb` (SQL workloads only).

### `generate_transactions()`

```python
def generate_transactions(out_dir, *, size='1GB', seed: int=0, rows_per_file: int=4000000, chunk_rows: int=500000, row_group_rows: int=131072, duplicate_rate: float=0.005) -> dict
```

Synthetic card transactions with a learnable fraud signal, written as Parquet until `size` on disk.

Columns: an identifier, a timestamp, amounts, a high-cardinality merchant id (500,000 values, part of the
signal), low-cardinality categories, counts and distances with missing values, a constant column, and
`is_fraud` (~1.5 % positive). `duplicate_rate` of rows are exact copies of earlier rows.

### `run_challenge()`

```python
def run_challenge(data, *, memory: str='4GB', workers: int=4, systems=SYSTEMS, workloads=WORKLOADS, out_dir='challenge-results', price_per_cpu_hour: float | None=None) -> dict
```

Run every (system, workload) pair under `memory` and write `results.json` and `REPORT.md` to `out_dir`.

### `render_report()`

```python
def render_report(result: dict) -> str
```

---

## `mlpilot.zerogpu.cli`

<sub>Source: [`mlpilot/zerogpu/cli.py`](https://github.com/DataSpoof/dataspoof-mlpilot/blob/main/mlpilot/zerogpu/cli.py)</sub>

`mlpilot zerogpu ...`: the Adaptive Compute Engine from the command line.

    mlpilot zerogpu resources                                  # RAM, cores, SSD, GPU of this machine
    mlpilot zerogpu profile  DATA [--target y] [--level full]  # one-pass profile with sketches
    mlpilot zerogpu plan     DATA --target y --max-memory 4GB  # the 8 answers + every plan compared
    mlpilot zerogpu fit      DATA --target y --max-memory 4GB --out model/ [--approve ALGO] [--resume]
    mlpilot zerogpu predict  MODEL DATA --out scores.parquet
    mlpilot zerogpu dedupe   DATA --out unique.parquet
    mlpilot zerogpu sql      "SELECT ... FROM data" DATA [--out result.parquet]
    mlpilot zerogpu challenge generate|run ...                 # the MLPilot 100GB Challenge

Exit codes: 0 done, 1 failed, 2 a substitution needs approval (`fit` without `--approve`), 3 no plan fits.

### `add_parser()`

```python
def add_parser(sub) -> None
```

### `run()`

```python
def run(a) -> int
```

---

## `mlpilot.zerogpu.engine`

<sub>Source: [`mlpilot/zerogpu/engine.py`](https://github.com/DataSpoof/dataspoof-mlpilot/blob/main/mlpilot/zerogpu/engine.py)</sub>

The Adaptive Compute Engine: profile -> plan -> execute -> measure, inside a memory, disk and accelerator budget.

    from mlpilot import MLPilot

    engine = MLPilot.Engine(execution="adaptive", max_memory="4GB", max_disk="100GB", accelerator="cpu", workers=4)
    plans = engine.plan("transactions/", target="is_fraud")      # the eight questions + candidate plans
    print(plans.summary())
    result = engine.fit(data="transactions/", target="is_fraud")  # runs the recommended plan
    print(result.summary())                                        # model, metrics, runtime, peak RAM, disk, cost
    engine.predict(result.model, "new_transactions/", output="scores.parquet")

Execution modes (`execution=`): `adaptive` (choose), `zerogpu` (CPU only: in memory, streaming or
out-of-core), `hybrid` (CPU for data work, GPU for training stages that benefit), `distributed` (CPU worker
processes, or a Dask cluster via `cluster=`), or force `in_memory` / `streaming` / `out_of_core`.

What is enforced while it runs: a governor samples the process tree's RSS; at 85 % of `max_memory` the batch
size halves, above it the run checkpoints and stops with `MemoryBudgetExceeded` (resume with `resume=True`);
spill files are capped by `max_disk`; DuckDB gets `memory_limit`, `temp_directory` and
`max_temp_directory_size`.

### class `ZeroGPUModel`

```python
class ZeroGPUModel:
```

A featurizer and a trained learner: scores Polars / pandas frames batch by batch.

**Constructor**

```python
ZeroGPUModel(featurizer: StreamingFeaturizer, learner, *, algorithm: str, task: str, target: str | None, metrics: dict | None=None, plan: str | None=None)
```

#### `ZeroGPUModel.classes` *(property)*

```python
classes
```

#### `ZeroGPUModel.predict()`

```python
predict(df) -> np.ndarray
```

#### `ZeroGPUModel.predict_proba()`

```python
predict_proba(df) -> np.ndarray
```

#### `ZeroGPUModel.score_samples()`

```python
score_samples(df) -> np.ndarray
```

#### `ZeroGPUModel.save()`

```python
save(path) -> Path
```

#### `ZeroGPUModel.load()` *(staticmethod)*

```python
load(path) -> ZeroGPUModel
```

Load a saved model. Only load files you trust: this unpickles.

### class `EngineResult`

```python
class EngineResult:
```

| Field | Type | Default |
|---|---|---|
| `model` | `ZeroGPUModel` | required |
| `plan` | `ExecutionPlan` | required |
| `metrics` | `dict` | required |
| `history` | `list` | required |
| `runtime_s` | `float` | required |
| `cpu_seconds` | `float` | required |
| `peak_rss` | `int` | required |
| `working_peak` | `int` | required |
| `memory_limit` | `int` | required |
| `pressure_events` | `int` | required |
| `batch_shrinks` | `int` | required |
| `disk_read_bytes` | `int` | required |
| `disk_write_bytes` | `int` | required |
| `spill_peak_bytes` | `int` | required |
| `rows_read` | `int` | required |
| `rows_trained` | `int` | required |
| `holdout_rows` | `int` | required |
| `duplicates_skipped` | `int` | required |
| `passes` | `int` | required |
| `throughput_rows_s` | `float` | required |
| `cost_usd` | `float` | required |
| `gpu_used` | `bool` | required |
| `resumed` | `bool` | required |
| `checkpoint` | `str \| None` | required |
| `timeline` | `list` | required |
| `planset` | `PlanSet \| None` | `None` |
| `substitution` | `Substitution \| None` | `None` |
| `notes` | `list` | `list()` |

#### `EngineResult.within_budget` *(property)*

```python
within_budget: bool
```

#### `EngineResult.predicted_vs_actual()`

```python
predicted_vs_actual() -> dict
```

#### `EngineResult.summary()`

```python
summary() -> str
```

#### `EngineResult.to_dict()`

```python
to_dict() -> dict
```

### class `Engine`

```python
class Engine:
```

See the module docstring. `price_per_cpu_hour` / `price_per_gpu_hour` override the list prices used
for cost estimates (default: `mlpilot.mci.price_per_hour`).

**Constructor**

```python
Engine(execution: str='adaptive', *, max_memory: Any=None, max_disk: Any=None, accelerator: str='cpu', workers: Any='auto', spill_dir=None, checkpoint_dir=None, cluster: str | None=None, seed: int=0, objective: str='balanced', measure_disk: bool=True)
```

#### `Engine.resources()`

```python
resources(*, refresh: bool=False) -> ResourceProfile
```

#### `Engine.budget()`

```python
budget() -> Budget
```

#### `Engine.allowed_modes()`

```python
allowed_modes() -> set
```

#### `Engine.profile()`

```python
profile(data, target: str | None=None, *, level: str='sample', **kw) -> DataProfile
```

#### `Engine.plan()`

```python
plan(data, target: str | None=None, *, algorithm: str='auto', task: str='auto', objective: str | None=None, filter=None, columns=None, epochs: int | None=None, pilot: bool=True, pilot_rows: int=40000, profile_level: str='sample', dedupe: bool=False, holdout: float=0.1, hash_dims: int=32, class_weight: str | None=None) -> PlanSet
```

Profile the data and return candidate plans with the recommended one (no training on the full data).

#### `Engine.fit()`

```python
fit(data, target: str | None=None, *, algorithm: str='auto', plan: PlanSet | str | None=None, approve_substitution: str | None=None, task: str='auto', objective: str | None=None, filter=None, columns=None, epochs: int | None=None, early_stopping: int=2, holdout: float=0.1, dedupe: bool=False, resume: bool=False, checkpoint_every: int=20, checkpoint_seconds: float=30.0, pilot: bool=True, pilot_rows: int=40000, profile_level: str='sample', class_weight: str | None=None, _fail_after_batches: int | None=None) -> EngineResult
```

Plan (unless `plan` is given) and run. `plan` may be a `PlanSet` (its recommended plan) or a
plan name from a PlanSet passed as `planset`-style string together with `algorithm`.

#### `Engine.predict()`

```python
predict(model: ZeroGPUModel | EngineResult, data, output: str | None=None, *, filter=None, keep=None, proba: bool=True, batch_rows: int | None=None) -> str | pl.DataFrame
```

Score `data` batch by batch. With `output` (a Parquet path) nothing is held in memory beyond one
batch; without it the scores come back as a frame (use for data that fits).

#### `Engine.sql()`

```python
sql(query: str, data=None, *, tables: dict | None=None, output: str | None=None) -> pl.DataFrame | str
```

Out-of-core SQL with DuckDB inside the budget (memory limit, spill directory, spill cap, threads).
`data` is registered as table `data`; `tables` maps more names to inputs.

#### `Engine.aggregate()`

```python
aggregate(data, by: list, aggs: dict, *, output: str | None=None) -> pl.DataFrame | str
```

Group-by aggregates out of core: `aggs={"amount": ["sum", "mean", "max"], "*": ["count"]}`.

#### `Engine.dedupe()`

```python
dedupe(data, output: str, *, subset=None, method: str='auto')
```

Remove duplicate rows into `output`: exact (DuckDB, spilling) when it fits, else a Bloom filter.

---

## `mlpilot.zerogpu.evaluate`

<sub>Source: [`mlpilot/zerogpu/evaluate.py`](https://github.com/DataSpoof/dataspoof-mlpilot/blob/main/mlpilot/zerogpu/evaluate.py)</sub>

Metrics and the pilot runner shared by the planner, algorithm substitution and the engine.

### `primary_metric()`

```python
def primary_metric(task: str, n_classes: int | None=None) -> tuple
```

(metric name, higher is better) used to rank plans.

### `score()`

```python
def score(task: str, y, pred=None, proba=None, n_classes: int | None=None) -> dict
```

### `holdout_mask()`

```python
def holdout_mask(row_hashes: np.ndarray, fraction: float) -> np.ndarray
```

Deterministic holdout membership from a row hash: the same rows on every pass, worker and resume.

### `class_weights()`

```python
def class_weights(counts: dict | None, classes: list | None, mode=None) -> np.ndarray | None
```

Per-class sample weights: `None` (default - ranking metrics such as AUC don't need them), `"balanced"`,
or `"auto"` (balanced when the smallest class is under 10 % of rows).

### `pilot()`

```python
def pilot(name: str, task: str, classes, Xtr, ytr, Xte, yte, *, passes: int=1, seed: int=0, workers: int=1, use_gpu: bool=False, y_mean: float=0.0, y_std: float=1.0, weights=None, chunk: int=8192, params: dict | None=None) -> dict
```

Train `name` on an in-memory pilot set and score it on the pilot holdout. Returns metric values,
training seconds and training throughput (rows per second per pass).

---

## `mlpilot.zerogpu.featurize`

<sub>Source: [`mlpilot/zerogpu/featurize.py`](https://github.com/DataSpoof/dataspoof-mlpilot/blob/main/mlpilot/zerogpu/featurize.py)</sub>

Streaming featurizer: turns any record batch into a fixed-width float32 matrix with statistics learned once,
from the profile, so batch 1 and batch 10,000 are encoded identically and nothing needs the whole dataset.

* numeric - median imputation (KLL / sample quantile), a missing-value indicator, clipping to a widened
  [p1, p99] range, standardisation.
* boolean - 0 / 1 with a missing indicator.
* datetime - days since epoch (standardised), month, day of week, hour.
* categorical (few values) - one-hot of every value seen in the profile, plus "other".
* high-cardinality - the signed hashing trick into `hash_dims` columns: fixed width for millions of
  values (merchant ids, zip codes), no vocabulary held in memory.

The output width is known before any data is read, which is what lets the planner compute memory.

### class `StreamingFeaturizer`

```python
class StreamingFeaturizer:
```

**Constructor**

```python
StreamingFeaturizer(*, onehot_max: int=32, hash_dims: int=32, clip: bool=True, missing_indicators: bool=True)
```

#### `StreamingFeaturizer.fit()`

```python
fit(profile, features=None) -> StreamingFeaturizer
```

Learn the encoding from a `DataProfile` (no data pass).

#### `StreamingFeaturizer.n_features` *(property)*

```python
n_features: int
```

#### `StreamingFeaturizer.input_columns` *(property)*

```python
input_columns: list
```

#### `StreamingFeaturizer.bytes_per_row()`

```python
bytes_per_row() -> int
```

#### `StreamingFeaturizer.transform()`

```python
transform(df: pl.DataFrame) -> np.ndarray
```

#### `StreamingFeaturizer.target_array()`

```python
target_array(df: pl.DataFrame) -> np.ndarray
```

Labels as class indices (classification, -1 for unseen) or float64 values (regression).

#### `StreamingFeaturizer.decode()`

```python
decode(idx) -> list
```

#### `StreamingFeaturizer.describe()`

```python
describe() -> dict
```

---

## `mlpilot.zerogpu.planner`

<sub>Source: [`mlpilot/zerogpu/planner.py`](https://github.com/DataSpoof/dataspoof-mlpilot/blob/main/mlpilot/zerogpu/planner.py)</sub>

Intelligent execution planner: candidate plans for a workload under a memory, disk and accelerator budget,
each with predicted peak RAM, temporary SSD, runtime, quality and cost, and a recommendation.

Before choosing, the planner answers the eight questions explicitly (`PlanSet.answers`):

1. How large is the dataset?               (footers: bytes on disk, rows, bytes in memory)
2. How much RAM is available?              (measured, and the budget's working set)
3. How many CPU cores are available?
4. How much SSD space is available?        (free space and measured write / read speed)
5. Which algorithms can run incrementally? (the catalogue's families)
6. Which operations require disk spilling? (per plan: SQL / dedupe / external-memory pages)
7. Can we avoid processing unnecessary columns or rows? (pruning, pushdown, sampling, duplicates)
8. What is the lowest-cost execution strategy that meets the goal?

Quality comes from pilots (each candidate trained on the same block sample at two sizes, extrapolated with a
learning curve); runtime from measured read, featurize and training throughput; memory from each algorithm's
memory model plus the measured bytes per row. Every number says what it is based on.

### class `ExecutionPlan`

```python
class ExecutionPlan:
```

| Field | Type | Default |
|---|---|---|
| `name` | `str` | required |
| `family` | `str` | required |
| `mode` | `str` | required |
| `algorithm` | `str` | required |
| `label` | `str` | required |
| `accelerator` | `str` | required |
| `workers` | `int` | required |
| `batch_rows` | `int` | required |
| `partition_bytes` | `int` | required |
| `memory_limit` | `int` | required |
| `est_peak_memory` | `int` | required |
| `est_temp_disk` | `int` | required |
| `est_runtime_s` | `float \| None` | required |
| `runtime_range` | `tuple` | required |
| `metric` | `str` | required |
| `est_quality` | `float \| None` | required |
| `pilot_quality` | `float \| None` | required |
| `quality_basis` | `str` | required |
| `est_cost` | `float \| None` | required |
| `gpu` | `str` | required |
| `passes` | `int` | required |
| `train_rows` | `int \| None` | required |
| `holdout_rows` | `int` | required |
| `fits` | `bool` | required |
| `reasons` | `list` | required |
| `spills` | `list` | required |
| `stages` | `list` | required |
| `notes` | `list` | `list()` |

#### `ExecutionPlan.execution` *(property)*

```python
execution: str
```

#### `ExecutionPlan.table()`

```python
table(profile=None) -> list
```

The execution estimate, resource by resource.

#### `ExecutionPlan.to_dict()`

```python
to_dict() -> dict
```

### class `PlanSet`

```python
class PlanSet:
```

| Field | Type | Default |
|---|---|---|
| `profile` | `Any` | required |
| `resources` | `Any` | required |
| `budget` | `Any` | required |
| `plans` | `list` | required |
| `recommended` | `str \| None` | required |
| `why` | `str` | required |
| `answers` | `list` | required |
| `reduction` | `dict` | required |
| `metric` | `str` | required |
| `higher_is_better` | `bool` | required |
| `objective` | `str` | required |
| `featurizer` | `Any` | required |
| `pilots` | `dict` | required |
| `warnings` | `list` | required |
| `substitution` | `Any` | `None` |
| `seconds` | `float` | `0.0` |
| `measured` | `dict` | `dict()` |

#### `PlanSet.get()`

```python
get(name: str | None=None) -> ExecutionPlan
```

#### `PlanSet.best` *(property)*

```python
best: ExecutionPlan | None
```

#### `PlanSet.compare()`

```python
compare() -> pl.DataFrame
```

#### `PlanSet.summary()`

```python
summary() -> str
```

#### `PlanSet.to_dict()`

```python
to_dict() -> dict
```

### `build_plans()`

```python
def build_plans(engine, src, profile, *, algorithm: str='auto', objective: str='balanced', filter=None, epochs: int | None=None, pilot_enabled: bool=True, pilot_rows: int=40000, holdout: float=0.1, hash_dims: int=32, onehot_max: int=32, candidates=None, dedupe: bool=False, task: str | None=None, class_weight: str | None=None, isolate_pilots: bool=True) -> PlanSet
```

---

## `mlpilot.zerogpu.profile`

<sub>Source: [`mlpilot/zerogpu/profile.py`](https://github.com/DataSpoof/dataspoof-mlpilot/blob/main/mlpilot/zerogpu/profile.py)</sub>

Data profiler: what a dataset contains, learned at the cheapest level that answers the question.

Three levels, each a superset of the one before:

* `metadata` - file footers only (no data pages): rows, bytes on disk and in memory, column types, nulls and
  min / max from Parquet statistics. Seconds for 100 GB.
* `sample` (default) - plus a block sample (random row groups): null rates, cardinality in the sample,
  quantiles, top values, column roles. Reads ~100,000 rows whatever the size.
* `full` - plus one streaming pass with mergeable sketches: exact counts and nulls, HyperLogLog distinct
  counts, KLL quantiles, top values, duplicate rows (Bloom filter) and the exact target distribution.
  Fixed memory per column; partitions can be profiled on several workers and merged.

The profile also decides each column's *role* (numeric, categorical, high-cardinality, datetime, boolean,
identifier, constant, mostly-null, free text), which is how columns get pruned before any heavy work.

### class `ColumnStats`

```python
class ColumnStats:
```

Mergeable one-pass statistics for one column (fixed memory: an HLL, a KLL and up to `top_capacity`
value counts).

**Constructor**

```python
ColumnStats(name: str, kind: str, *, hll_p: int=12, kll_k: int=200, top_capacity: int=256)
```

#### `ColumnStats.update()`

```python
update(s: pl.Series)
```

#### `ColumnStats.merge()`

```python
merge(o: ColumnStats) -> ColumnStats
```

#### `ColumnStats.memory_bytes` *(property)*

```python
memory_bytes: int
```

### class `ColumnProfile`

```python
class ColumnProfile:
```

| Field | Type | Default |
|---|---|---|
| `name` | `str` | required |
| `dtype` | `str` | required |
| `kind` | `str` | required |
| `role` | `str` | `'unknown'` |
| `reason` | `str` | `''` |
| `null_frac` | `float` | `0.0` |
| `distinct` | `float \| None` | `None` |
| `distinct_method` | `str` | `'sample'` |
| `seen` | `int` | `0` |
| `mean` | `float \| None` | `None` |
| `std` | `float \| None` | `None` |
| `min` | `Any` | `None` |
| `max` | `Any` | `None` |
| `quantiles` | `dict` | `dict()` |
| `top` | `list` | `list()` |
| `avg_length` | `float \| None` | `None` |
| `memory_bytes` | `int \| None` | `None` |

#### `ColumnProfile.median` *(property)*

```python
median: float | None
```

#### `ColumnProfile.to_dict()`

```python
to_dict() -> dict
```

### class `DataProfile`

```python
class DataProfile:
```

| Field | Type | Default |
|---|---|---|
| `level` | `str` | required |
| `format` | `str` | required |
| `disk_bytes` | `int` | required |
| `rows` | `int \| None` | required |
| `rows_exact` | `bool` | required |
| `in_memory_bytes` | `int \| None` | required |
| `columns` | `dict` | required |
| `target` | `str \| None` | `None` |
| `task` | `str \| None` | `None` |
| `classes` | `list \| None` | `None` |
| `class_counts` | `dict \| None` | `None` |
| `duplicates` | `int \| None` | `None` |
| `duplicates_method` | `str \| None` | `None` |
| `sample_rows` | `int` | `0` |
| `seconds` | `float` | `0.0` |
| `sketch_memory_bytes` | `int` | `0` |
| `notes` | `list` | `list()` |

#### `DataProfile.bytes_per_row` *(property)*

```python
bytes_per_row: float
```

#### `DataProfile.features()`

```python
features() -> list
```

#### `DataProfile.pruned()`

```python
pruned() -> dict
```

#### `DataProfile.positive_rate` *(property)*

```python
positive_rate: float | None
```

#### `DataProfile.summary()`

```python
summary() -> str
```

#### `DataProfile.to_dict()`

```python
to_dict() -> dict
```

### `profile_data()`

```python
def profile_data(data, target: str | None=None, *, level: str='sample', task: str='auto', sample_rows: int=100000, columns=None, filter=None, workers: int=1, memory_limit: str | None=None, temp_dir: str | None=None, dedupe: bool=True, batch_rows: int=65536, seed: int=0, onehot_max: int=32) -> DataProfile
```

Profile `data` at `level` ("metadata" | "sample" | "full"). `workers > 1` sketches file partitions in
parallel processes and merges the sketches (full level).

---

## `mlpilot.zerogpu.reduction`

<sub>Source: [`mlpilot/zerogpu/reduction.py`](https://github.com/DataSpoof/dataspoof-mlpilot/blob/main/mlpilot/zerogpu/reduction.py)</sub>

Intelligent data reduction: decide what does not need to be read, kept or computed before paying for it.

* `column_pruning` - only the target and useful features are read; identifiers, constants,
  mostly-null and free-text columns are dropped, with the bytes saved per pass (from Parquet footers).
* `predicate_pushdown` - how many row groups a filter skips using footer min / max statistics alone.
* `select_features` - keep the input columns that carry signal (permutation importance of a gradient-
  boosted model on a pilot sample, summed back to each source column).
* `dedupe` - streaming duplicate removal in fixed memory (Bloom filter) or exact (DuckDB, spills to SSD).
* `IncrementalAggregator` - group-by aggregates kept as mergeable partials and updated with only the
  files that are new since the last run.
* `adaptive_sample_size` - the smallest sample whose learning curve is within `tolerance` of the
  projected full-data quality.

### `column_pruning()`

```python
def column_pruning(profile, src, features: list | None=None) -> dict
```

Which columns are read, which are dropped and why, and the I/O saved on every pass.

### `predicate_pushdown()`

```python
def predicate_pushdown(src, filter: dict | None) -> dict
```

Row groups a `{"col": value | [values] | (op, value)}` filter can skip from footer statistics alone.

### `select_features()`

```python
def select_features(X: np.ndarray, y: np.ndarray, names: list, inputs: list, task: str, *, min_share: float=0.005, seed: int=0, max_rows: int=50000) -> dict
```

Importance of each *input column* (its encoded features summed) from a gradient-boosted model on a
sample; columns under `min_share` of the total are proposed for removal.

### `adaptive_sample_size()`

```python
def adaptive_sample_size(points: list, full_rows: int, *, tolerance: float=0.002, higher_is_better: bool=True) -> dict
```

From pilot (rows, metric, seconds) points: the projected full-data metric and the smallest sample within
`tolerance` of it.

### class `DedupeReport`

```python
class DedupeReport:
```

| Field | Type | Default |
|---|---|---|
| `rows_in` | `int` | required |
| `rows_out` | `int` | required |
| `duplicates` | `int` | required |
| `method` | `str` | required |
| `memory_bytes` | `int` | required |
| `seconds` | `float` | required |
| `output` | `str \| None` | required |

#### `DedupeReport.summary()`

```python
summary() -> str
```

### `dedupe()`

```python
def dedupe(data, output: str, *, subset=None, method: str='auto', fp_rate: float=0.0001, batch_rows: int=262144, memory_limit: str | None=None, temp_dir: str | None=None, max_disk: str | None=None, expected_rows: int | None=None) -> DedupeReport
```

Write `data` without duplicate rows (over `subset` columns, or all) to `output` (Parquet).

`method="bloom"` streams once in fixed memory (a false positive drops a unique row with probability
`fp_rate`); `"exact"` uses DuckDB's `DISTINCT` with spilling (`memory_limit`, `temp_dir`);
`"auto"` picks exact when the hash table fits `memory_limit`, else Bloom.

### `small_files()`

```python
def small_files(src, *, min_file_bytes: int=32 * 1024 ** 2) -> dict | None
```

The small-file problem, measured: many files below `min_file_bytes` each cost an open, a footer read and
a scheduling slot. `None` when the dataset is fine (fewer than 64 files or a large enough average).

### `compact()`

```python
def compact(data, output: str, *, target_file_bytes: str | int='256MB', columns=None, filter=None, compression: str='zstd', partition_by=None) -> dict
```

Rewrite many small files as few large Parquet files of about `target_file_bytes` (on disk), streaming
batch by batch in bounded memory. Rows per file come from the measured on-disk bytes per row.

### class `IncrementalAggregator`

```python
class IncrementalAggregator:
```

Group-by aggregates over a growing dataset, updated with only new or changed files.

```python
agg = IncrementalAggregator("state/", by=["merchant"], sums=["amount"], mins=["amount"], maxs=["amount"])
agg.update("s3://lake/transactions/")     # first run: every file; later runs: only new files
agg.result()                               # count, sum, mean, min, max per merchant
```

Partials (count, sum, min, max) are mergeable, so the state is a small Parquet table whatever the data size.

**Constructor**

```python
IncrementalAggregator(state_dir, *, by: list, sums=(), mins=(), maxs=(), memory_limit: str | None=None)
```

#### `IncrementalAggregator.update()`

```python
update(data) -> dict
```

#### `IncrementalAggregator.result()`

```python
result() -> pl.DataFrame
```

---

## `mlpilot.zerogpu.resources`

<sub>Source: [`mlpilot/zerogpu/resources.py`](https://github.com/DataSpoof/dataspoof-mlpilot/blob/main/mlpilot/zerogpu/resources.py)</sub>

Resource profile and budgets: what this machine has, what a workflow may use, and the governor that holds
it to that.

* `resource_profile` - RAM (total / available / this process), CPU cores, SSD free space and measured
  sequential write / read speed at the spill directory, GPUs.
* `Budget` - `max_memory` (whole process, RSS), `max_disk` (spill), `workers`, `accelerator`;
  the *working* memory is what is left after the process's own baseline (Python, libraries).
* `MemoryGovernor` - a background sampler of the process tree's RSS: records the peak, raises a
  *pressure* flag at 85 % of the budget (the engine halves its batch size) and an *exceeded* flag above it
  (the engine checkpoints and stops with `MemoryBudgetExceeded` instead of letting the OS kill it).
* `IOMeter` - bytes read and written by the process tree and the peak size of the spill directory.

### class `DiskBudgetExceeded`

```python
class DiskBudgetExceeded(RuntimeError):
```

Spill files grew past `max_disk`.

### `tree_rss()`

```python
def tree_rss(proc=None) -> int
```

Resident memory of a process and all its children (worker processes count against the budget).

### `dir_size()`

```python
def dir_size(path) -> int
```

### class `ResourceProfile`

```python
class ResourceProfile:
```

| Field | Type | Default |
|---|---|---|
| `cpus` | `int` | required |
| `physical_cpus` | `int \| None` | required |
| `total_ram` | `int \| None` | required |
| `available_ram` | `int \| None` | required |
| `process_rss` | `int` | required |
| `spill_dir` | `str` | required |
| `disk_free` | `int` | required |
| `disk_write_bps` | `float \| None` | required |
| `disk_read_bps` | `float \| None` | required |
| `gpus` | `list` | required |
| `cpu_model` | `str \| None` | `None` |
| `os` | `str \| None` | `None` |

#### `ResourceProfile.has_gpu` *(property)*

```python
has_gpu: bool
```

#### `ResourceProfile.to_dict()`

```python
to_dict() -> dict
```

#### `ResourceProfile.summary()`

```python
summary() -> str
```

### `resource_profile()`

```python
def resource_profile(spill_dir=None, *, measure_disk: bool=True, gpus: bool=True) -> ResourceProfile
```

Measure this machine now. `measure_disk` writes and reads a 64 MB probe in `spill_dir`.

### class `Budget`

```python
class Budget:
```

What a workflow may use. `max_memory` caps the whole process tree's RSS (default: 70 % of available
RAM); `max_disk` caps spill files (default: 50 % of free space); `workers` CPU processes / threads.

| Field | Type | Default |
|---|---|---|
| `max_memory` | `Any` | `None` |
| `max_disk` | `Any` | `None` |
| `workers` | `Any` | `'auto'` |
| `accelerator` | `str` | `'cpu'` |
| `spill_dir` | `Any` | `None` |

#### `Budget.resolve()`

```python
resolve(res: ResourceProfile) -> Budget
```

#### `Budget.warnings()`

```python
warnings(res: ResourceProfile) -> list
```

#### `Budget.to_dict()`

```python
to_dict() -> dict
```

### class `MemoryGovernor`

```python
class MemoryGovernor:
```

Samples RSS of the process tree every `interval` seconds while a workflow runs.

**Constructor**

```python
MemoryGovernor(limit_bytes: int, *, soft: float=0.85, interval: float=0.05)
```

#### `MemoryGovernor.take_pressure()`

```python
take_pressure() -> bool
```

True once per pressure episode (the caller shrinks its batches, then the flag re-arms).

#### `MemoryGovernor.check()`

```python
check(where: str='')
```

#### `MemoryGovernor.working_peak` *(property)*

```python
working_peak: int
```

### class `IOMeter`

```python
class IOMeter:
```

Disk bytes read / written by this process tree between `start` and `stop`, and the spill peak.

**Constructor**

```python
IOMeter(spill_dir=None, max_disk: int | None=None)
```

#### `IOMeter.start()`

```python
start() -> IOMeter
```

#### `IOMeter.sample_spill()`

```python
sample_spill() -> int
```

#### `IOMeter.stop()`

```python
stop() -> IOMeter
```

---

## `mlpilot.zerogpu.sketches`

<sub>Source: [`mlpilot/zerogpu/sketches.py`](https://github.com/DataSpoof/dataspoof-mlpilot/blob/main/mlpilot/zerogpu/sketches.py)</sub>

Memory-bounded, mergeable sketches: the statistics that let MLPilot look at 100 GB with a few MB of RAM.

* `HyperLogLog` - approximate distinct count (cardinality) in `2**p` bytes; ~`1.04 / sqrt(2**p)` error.
* `KLLQuantiles` - approximate quantiles (median, p99, histogram edges) in `O(k log(n/k))` values.
* `BloomFilter` - duplicate detection in a fixed number of bits at a chosen false-positive rate.
* `hash_series` / `hash_rows` - 64-bit hashes of values or whole rows (Polars, vectorised).

Each sketch runs in the Rust core (`mlpilot._rustcore`, GIL released) when it is built, else in the
pure-NumPy implementation below: same algorithm, same byte layout, so a sketch serialised by one can be
loaded by the other. `merge` combines sketches built on different partitions or workers, and every
sketch pickles (it travels to and from worker processes).

### `backend()`

```python
def backend() -> str
```

`"rust"` when the compiled sketches are available, else `"numpy"`.

### `mix64()`

```python
def mix64(h: np.ndarray) -> np.ndarray
```

splitmix64 finaliser (vectorised, wraps modulo 2**64) - identical to the Rust `mix64`.

### `hash_series()`

```python
def hash_series(s: pl.Series) -> np.ndarray
```

64-bit hashes of a column's non-null values (Polars' hash with a fixed seed: consistent within one
process and Polars version - right for sketches; use `hash_strings` for anything persisted).

### `hash_rows()`

```python
def hash_rows(df: pl.DataFrame) -> np.ndarray
```

One 64-bit hash per row over every column (nulls included) - the key for duplicate detection and the
deterministic holdout split.

### `hash_strings()`

```python
def hash_strings(s: pl.Series) -> np.ndarray
```

Stable 64-bit hashes (FNV-1a + splitmix64) of a column's non-null values as UTF-8 strings: identical on
every platform, Polars version and run, so hashed features saved in a model stay valid.

### class `HyperLogLog`

```python
class HyperLogLog:
```

Approximate distinct count. `HyperLogLog(p=14)` uses 16 KB whatever the data size (~0.8 % error).

**Constructor**

```python
HyperLogLog(p: int=14, *, _impl: Any=None)
```

#### `HyperLogLog.update()`

```python
update(hashes) -> HyperLogLog
```

#### `HyperLogLog.update_series()`

```python
update_series(s: pl.Series) -> HyperLogLog
```

#### `HyperLogLog.merge()`

```python
merge(other: HyperLogLog) -> HyperLogLog
```

#### `HyperLogLog.estimate()`

```python
estimate() -> float
```

#### `HyperLogLog.memory_bytes` *(property)*

```python
memory_bytes: int
```

#### `HyperLogLog.relative_error` *(property)*

```python
relative_error: float
```

#### `HyperLogLog.to_bytes()`

```python
to_bytes() -> bytes
```

#### `HyperLogLog.from_bytes()` *(classmethod)*

```python
from_bytes(data: bytes) -> HyperLogLog
```

### class `KLLQuantiles`

```python
class KLLQuantiles:
```

Approximate quantiles over a stream: `KLLQuantiles(k=200)` keeps a few thousand values for any n
(rank error about 1.7 / k).

**Constructor**

```python
KLLQuantiles(k: int=200, seed: int=0, *, _impl: Any=None)
```

#### `KLLQuantiles.update()`

```python
update(values) -> KLLQuantiles
```

#### `KLLQuantiles.merge()`

```python
merge(other: KLLQuantiles) -> KLLQuantiles
```

#### `KLLQuantiles.quantiles()`

```python
quantiles(qs) -> list
```

#### `KLLQuantiles.quantile()`

```python
quantile(q: float) -> float
```

#### `KLLQuantiles.count` *(property)*

```python
count: int
```

#### `KLLQuantiles.retained` *(property)*

```python
retained: int
```

#### `KLLQuantiles.memory_bytes` *(property)*

```python
memory_bytes: int
```

#### `KLLQuantiles.to_bytes()`

```python
to_bytes() -> bytes
```

#### `KLLQuantiles.from_bytes()` *(classmethod)*

```python
from_bytes(data: bytes) -> KLLQuantiles
```

### class `BloomFilter`

```python
class BloomFilter:
```

`BloomFilter(capacity=100_000_000, fp_rate=0.001)`: "seen this row before?" in ~180 MB for 100 M rows.
`insert(hashes)` returns a boolean array, True where the row was (probably) already seen.

**Constructor**

```python
BloomFilter(capacity: int, fp_rate: float=0.001, *, _impl: Any=None)
```

#### `BloomFilter.bytes_for()` *(staticmethod)*

```python
bytes_for(capacity: int, fp_rate: float=0.001) -> int
```

#### `BloomFilter.insert()`

```python
insert(hashes) -> np.ndarray
```

#### `BloomFilter.merge()`

```python
merge(other: BloomFilter) -> BloomFilter
```

#### `BloomFilter.memory_bytes` *(property)*

```python
memory_bytes: int
```

#### `BloomFilter.inserted` *(property)*

```python
inserted: int
```

#### `BloomFilter.to_bytes()`

```python
to_bytes() -> bytes
```

#### `BloomFilter.from_bytes()` *(classmethod)*

```python
from_bytes(data: bytes) -> BloomFilter
```

### `hash_buckets()`

```python
def hash_buckets(hashes, buckets: int) -> tuple
```

The hashing trick: (bucket index, sign +-1) per 64-bit hash, for high-cardinality categories.

---

## `mlpilot.zerogpu.source`

<sub>Source: [`mlpilot/zerogpu/source.py`](https://github.com/DataSpoof/dataspoof-mlpilot/blob/main/mlpilot/zerogpu/source.py)</sub>

One view over every input the engine accepts: a file, folder, glob or bucket prefix (Parquet, CSV, NDJSON,
Arrow IPC), a `BigDataset`, or an in-memory Polars / pandas frame.

What it adds for planning: Parquet footers read without touching data (rows, row groups, per-column
uncompressed bytes, null counts, min / max), block sampling (random row groups instead of a full pass) and
a DuckDB table expression for out-of-core SQL.

### class `ColumnMeta`

```python
class ColumnMeta:
```

| Field | Type | Default |
|---|---|---|
| `name` | `str` | required |
| `dtype` | `str` | required |
| `uncompressed_bytes` | `int \| None` | `None` |
| `compressed_bytes` | `int \| None` | `None` |
| `null_count` | `int \| None` | `None` |
| `min` | `Any` | `None` |
| `max` | `Any` | `None` |

### class `Source`

```python
class Source:
```

**Constructor**

```python
Source(dataset: BigDataset | None=None, frame: pl.DataFrame | None=None, uri: str | None=None)
```

#### `Source.in_memory` *(property)*

```python
in_memory: bool
```

#### `Source.files` *(property)*

```python
files: list
```

#### `Source.format` *(property)*

```python
format: str
```

#### `Source.disk_bytes` *(property)*

```python
disk_bytes: int
```

#### `Source.remote` *(property)*

```python
remote: bool
```

#### `Source.fingerprint()`

```python
fingerprint() -> str
```

#### `Source.schema()`

```python
schema() -> dict
```

Column -> Polars dtype (first file / the frame).

#### `Source.parquet_meta()`

```python
parquet_meta() -> dict | None
```

Footer metadata of every Parquet file (no data pages read): rows, row groups and per-column bytes,
nulls and min / max from the column statistics.

#### `Source.count_rows()`

```python
count_rows(*, exact: bool=False) -> int | None
```

#### `Source.batches()`

```python
batches(*, columns=None, filter=None, batch_rows: int=65536, files=None)
```

Record batches of at most `batch_rows` rows, projected to `columns` and filtered at the reader.

#### `Source.block_sample()`

```python
block_sample(n: int=100000, *, seed: int=0, columns=None, filter=None) -> pl.DataFrame
```

About `n` rows read from randomly chosen row groups (Parquet) or files (other formats), not a
full pass. In-memory frames are sampled row-wise. CSV without row groups is sampled by whole files,
so a single big CSV gives its first rows: convert it to Parquet for random blocks.

#### `Source.partitions()`

```python
partitions(target_bytes='128MB') -> list
```

#### `Source.duckdb_table()`

```python
duckdb_table() -> str
```

A DuckDB table expression over the files (`read_parquet([...])` / `read_csv_auto`).

### `as_source()`

```python
def as_source(data, **storage_options) -> Source
```

---

## `mlpilot.zerogpu.substitution`

<sub>Source: [`mlpilot/zerogpu/substitution.py`](https://github.com/DataSpoof/dataspoof-mlpilot/blob/main/mlpilot/zerogpu/substitution.py)</sub>

Automatic algorithm substitution, never silent.

When the algorithm you asked for does not fit the budget (say a random forest on 100 GB with 4 GB of RAM):

1. its memory need is estimated from its memory model (before anything is trained);
2. lower-memory alternatives are listed: the same algorithm on a sample that fits, external-memory
   gradient boosting, incremental learners;
3. the requested algorithm and every alternative are trained on the *same* representative sample and scored on
   the same holdout;
4. the accuracy / memory / runtime trade-off is written out;
5. the engine stops with `SubstitutionRequired` until you approve one
   (`engine.fit(..., approve_substitution="xgboost_external")` or `proposal.approve(...)`).

The approval (who, when, which alternative) is recorded in the result.

### class `SubstitutionRequired`

```python
class SubstitutionRequired(RuntimeError):
```

The requested algorithm does not fit; `.proposal` holds the alternatives and their trade-offs.

**Constructor**

```python
SubstitutionRequired(proposal: Substitution)
```

### class `Substitution`

```python
class Substitution:
```

| Field | Type | Default |
|---|---|---|
| `requested` | `str` | required |
| `requested_label` | `str` | required |
| `reason` | `str` | required |
| `requested_memory` | `int` | required |
| `working_budget` | `int` | required |
| `metric` | `str` | required |
| `higher_is_better` | `bool` | required |
| `requested_quality` | `float \| None` | required |
| `sample_rows` | `int \| None` | required |
| `alternatives` | `list` | required |
| `approved` | `str \| None` | `None` |
| `approved_by` | `str \| None` | `None` |
| `approved_at` | `str \| None` | `None` |

#### `Substitution.approve()`

```python
approve(choice: str, *, by: str | None=None) -> Substitution
```

Approve one alternative by algorithm or plan name (`"recommended"`: the first one listed).

#### `Substitution.summary()`

```python
summary() -> str
```

#### `Substitution.to_dict()`

```python
to_dict() -> dict
```

### `propose_substitution()`

```python
def propose_substitution(planset, requested: str) -> Substitution | None
```

A proposal when no plan of `requested` (on all rows) fits; `None` when it does.
