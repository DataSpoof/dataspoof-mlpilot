# Compute intelligence: API reference

Generated from the source docstrings. For a task-oriented introduction, read the [Compute intelligence guide](../guide/compute-intelligence.md).

**On this page:**

- [`mlpilot.mci`](#mlpilotmci)
- [`mlpilot.mci.allocate`](#mlpilotmciallocate): `expected_improvement`, `gaussian_expectation`, `Utility`, `Action`, `Decision`, `AllocationResult`, `allocate`
- [`mlpilot.mci.cache`](#mlpilotmcicache): `fingerprint`, `ComputeCache`
- [`mlpilot.mci.estimate`](#mlpilotmciestimate): `price_per_hour`, `FrameEstimate`, `estimate_frame`, `TrainingEstimate`, `estimate_training`, `LearningCurve`, `fit_curve`, `learning_curve`
- [`mlpilot.mci.ledger`](#mlpilotmciledger): `Prediction`, `ComputeLedger`, `similarity`, `OutcomeModel`
- [`mlpilot.mci.planner`](#mlpilotmciplanner): `Goal`, `ExecutionPlan`, `PlanSet`, `plan_goal`, `ExecutionResult`, `execute`
- [`mlpilot.mci.profiler`](#mlpilotmciprofiler): `StageStats`, `ProfileReport`, `Profiler`, `profile_pipeline`

---

## `mlpilot.mci`

<sub>Source: [`mlpilot/mci/__init__.py`](https://github.com/DataSpoof/dataspoof-mlpilot/blob/main/mlpilot/mci/__init__.py)</sub>

MLPilot Compute Intelligence: measure, skip, predict and plan before spending compute.

* `Profiler` / `profile_pipeline`: where a workflow spends time, CPU, memory and I/O, and why
  (cpu-bound, io-bound, memory-heavy, waiting, single-core), with what to do about the bottleneck.
* `ComputeCache`: computation elimination. Function results keyed by code + data content, and
  pipeline prefixes reused with their fitted state, so unchanged work is loaded instead of recomputed.
* `estimate_frame`, `estimate_training`, `learning_curve`: predicted memory, runtime,
  OOM risk, the batch size that fits, cost, and expected model quality, measured on samples and pilots.
* `Goal`, `plan_goal`, `execute`: "what do you want to accomplish?" Candidate plans
  with expected quality, time, cost and memory, a recommendation with its reasons, then the real run
  compared with the prediction.
* `allocate`, `Utility`, `Action`, `ComputeLedger`: value of computation. One
  decision at a time, run whatever is expected to be worth most more than it costs (cheap looks first
  when they're informative), log the prediction next to the outcome, and learn from the log.

Deterministic measurement first: nothing here guesses where it can measure, and every estimate lists its
assumptions.

---

## `mlpilot.mci.allocate`

<sub>Source: [`mlpilot/mci/allocate.py`](https://github.com/DataSpoof/dataspoof-mlpilot/blob/main/mlpilot/mci/allocate.py)</sub>

Value of computation: spend compute where it is expected to pay, one decision at a time.

```python
res = allocate(df, "churn", budget_usd=0.50, utility=Utility(usd_per_point=300))
print(res.summary())
```

At every step the allocator looks at what it could do next across the model lifecycle:

* **data**: train a model family on 10%, 30% or all of the rows (cheap looks first, if they pay);
* **features**: a feature step (date parts built in; add your own with `Action`);
* **train**: each model family (linear, gradient boosting, random forest, LightGBM / XGBoost when
  installed, or your own `fit`);
* **tune**: rounds of hyperparameter search for a family that has a full model;
* **ensemble**: a blend of the best models.

For each one it predicts the outcome (the score, its uncertainty, the time, the chance of failure),
from learning curves on the runs so far and from the `ComputeLedger` of past
decisions. It then values the computation:

* **direct value**: the expected improvement over the best model so far, `E[max(0, score - best)]`,
  times what a point of the metric is worth (`Utility`), times the chance it doesn't fail;
* **information value** (small-sample runs only): how much a cheap look improves the decision about
  the expensive full run. A preposterior calculation: the full run's forecast after the look, its
  spread over the possible results of the look, and the expected net value of deciding then rather
  than now;
* **cost**: expected seconds times the price of the machine (and of waiting, if you say so).

It runs the action with the highest net value (value + information value - cost), records the
prediction and the outcome in the ledger, updates, and repeats. It stops when nothing left is worth its
cost, or the budget or time limit can't pay for anything more. The result says what it did and why,
step by step, with each prediction next to what happened.

Assumptions, stated where they bite: lookahead is one step for small-sample runs and myopic otherwise
(a full run's value doesn't count the tuning it unlocks); a running computation isn't interrupted, so
the last step can overshoot the budget by its own prediction error; decisions are scored on a
validation split and the reported quality is on a separate test split.

### `expected_improvement()`

```python
def expected_improvement(mu: float, sd: float, best: float) -> float
```

`E[max(0, X - best)]` for `X ~ N(mu, sd^2)`: what a computation is expected to add over the best
result so far.

### `gaussian_expectation()`

```python
def gaussian_expectation(f: Callable[[float], float], mu: float, sd: float) -> float
```

`E[f(X)]` for `X ~ N(mu, sd^2)`, over 64 equal-probability bins.

### class `Utility`

```python
class Utility:
```

What results and compute are worth.

`usd_per_point`: the value of +1.0 of the metric (300 means +0.01 AUC is worth $3; for RMSE or MAE,
a reduction of 1.0). Without it, the whole budget is taken to be worth +0.02 of the metric.
`usd_per_hour`: the price of this machine (default: list price for its CPUs, `AC_PRICE_*`).
`usd_per_wait_hour`: what an hour of waiting costs you, on top of the machine.

| Field | Type | Default |
|---|---|---|
| `usd_per_point` | `float \| None` | `None` |
| `usd_per_hour` | `float \| None` | `None` |
| `usd_per_wait_hour` | `float` | `0.0` |

### class `Action`

```python
class Action:
```

One computation the allocator can choose. The built-in ones are made by `allocate`; pass
your own in `actions=`:

* `Action("drop_outliers", stage="data", transform=fn)`: a data or feature step, a function
  `df -> df` or an object with `fit`/`transform` (an MLPilot step or pipeline). It is fitted on
  the training split, applied to all splits, and kept only if the best model refitted on the
  transformed data does better on validation;
* `Action("my_model", stage="train", fit=fn)`: another model, `fit(train_df) -> model` with
  `predict(df)` (and `predict_proba(df)` for AUC), both taking frames without the target.

`prior_gain` is your guess of the metric change `(mean, sd)` and `prior_seconds` of the time;
the ledger corrects both over time.

| Field | Type | Default |
|---|---|---|
| `name` | `str` | required |
| `stage` | `str` | required |
| `family` | `str \| None` | `None` |
| `fraction` | `float` | `1.0` |
| `round` | `int` | `1` |
| `transform` | `object` | `None` |
| `fit` | `Callable \| None` | `None` |
| `prior_gain` | `tuple` | `(0.0, 0.01)` |
| `prior_seconds` | `float \| None` | `None` |

### class `Decision`

```python
class Decision:
```

| Field | Type | Default |
|---|---|---|
| `step` | `int` | required |
| `action` | `str` | required |
| `stage` | `str` | required |
| `reason` | `str` | required |
| `predicted` | `dict` | required |
| `value_usd` | `float` | required |
| `information_usd` | `float` | required |
| `cost_usd` | `float` | required |
| `net_usd` | `float` | required |
| `alternatives` | `list` | required |
| `actual` | `dict` | required |
| `best_after` | `dict` | required |

#### `Decision.to_dict()`

```python
to_dict() -> dict
```

### class `AllocationResult`

```python
class AllocationResult:
```

| Field | Type | Default |
|---|---|---|
| `metric` | `str` | required |
| `task` | `str` | required |
| `best` | `str` | required |
| `validation` | `float \| None` | required |
| `test` | `float \| None` | required |
| `baseline` | `float` | required |
| `model` | `object` | required |
| `decisions` | `list` | required |
| `spent_usd` | `float` | required |
| `spent_seconds` | `float` | required |
| `budget_usd` | `float` | required |
| `stop_reason` | `str` | required |
| `calibration` | `dict` | required |
| `families` | `list` | `list()` |
| `kept_steps` | `list` | `list()` |
| `session` | `str` | `''` |

#### `AllocationResult.exportable` *(property)*

```python
exportable: str | None
```

None when `save` can write the chosen model; otherwise why it can't.

#### `AllocationResult.save()`

```python
save(path)
```

Save the chosen model as an MLPilot model: `mlpilot.load_model(path)` reads it back (an
`AutoML`), the Hub registers and serves it. Kept data steps go with it when they
are MLPilot steps; a step given as a plain function, or a model given as `fit=`, can't be saved.

#### `AllocationResult.predict()`

```python
predict(df)
```

Predictions of the chosen model for raw rows (accepted data and feature steps are applied).

#### `AllocationResult.summary()`

```python
summary() -> str
```

#### `AllocationResult.to_dict()`

```python
to_dict() -> dict
```

### `allocate()`

```python
def allocate(data, target: str, *, metric: str='auto', budget_usd: float | None=None, time_limit_s: float | None=None, utility: Utility | None=None, families: list | None=None, actions: list | None=None, ledger: ComputeLedger | str | None=None, max_steps: int=40, seed: int=0, log=None, on_decision: Callable | None=None) -> AllocationResult
```

Spend up to `budget_usd` (or `time_limit_s`) of compute on `data` where it is expected to pay most.

`utility` says what a point of the metric is worth; `families` limits the model families;
`actions` adds your own data, feature or model steps; `ledger` (a `ComputeLedger` or a
path) keeps the decisions so later runs predict better. `on_decision(decision, spent_usd)` is called
after each computation (for progress). Returns an `AllocationResult`.

---

## `mlpilot.mci.cache`

<sub>Source: [`mlpilot/mci/cache.py`](https://github.com/DataSpoof/dataspoof-mlpilot/blob/main/mlpilot/mci/cache.py)</sub>

Computation elimination: don't recompute what hasn't changed.

```python
cache = ComputeCache(".mlpilot-cache")
@cache.cached
def build_features(df, window=30):
    ...                                       # expensive
X = build_features(df)                        # computed and stored
X = build_features(df)                        # same code, same data, same arguments: loaded, not computed
```

```python
out = cache.fit_transform(pipeline, df)       # reuses the longest unchanged prefix of a Pipeline
cache.stats()                                 # hits, misses, compute time saved, bytes stored
```

A result is keyed by the function's identity **and its source code** (editing the function invalidates
it), a fingerprint of each argument (DataFrames by their content, arrays by their bytes, the rest by
value) and an optional `version`. For an MLPilot `Pipeline`, every step prefix is keyed by the input
data's fingerprint and the configuration of the steps so far: change step 5 and steps 1-4 come from the
cache, fitted state included (stored as the pipeline's own JSON, never pickled), and only 5 onwards run.

Storage is a directory: Parquet for frames, `.npy` for arrays, JSON for plain values, and pickle only
for other Python objects (a cache directory is trusted like your own code: keep it private). Entries
record how long they took to compute, so `stats()` reports the time saved; `prune(max_bytes)` evicts
the least recently used.

### `fingerprint()`

```python
def fingerprint(obj) -> str
```

A content hash of a value (DataFrames by content, arrays by bytes, containers recursively).

### class `ComputeCache`

```python
class ComputeCache:
```

**Constructor**

```python
ComputeCache(root='.mlpilot-cache', *, enabled: bool=True)
```

#### `ComputeCache.has()`

```python
has(key: str) -> bool
```

#### `ComputeCache.get()`

```python
get(key: str)
```

#### `ComputeCache.put()`

```python
put(key: str, value, *, compute_s: float=0.0, label: str='') -> None
```

#### `ComputeCache.key_for()`

```python
key_for(fn, args=(), kwargs=None, *, version=None) -> str
```

#### `ComputeCache.cached()`

```python
cached(fn=None, *, version=None)
```

Decorator: reuse a call's result when the code, the arguments (by content) and `version` match.

#### `ComputeCache.fit_transform()`

```python
fit_transform(pipeline, df, *, min_step_seconds: float=0.0)
```

`pipeline.fit_transform(df)`, reusing the longest prefix of steps whose input and
configuration haven't changed (fitted state included). Prefixes that took less than
`min_step_seconds` to compute aren't stored.

#### `ComputeCache.entries()`

```python
entries() -> list[dict]
```

#### `ComputeCache.stats()`

```python
stats() -> dict
```

#### `ComputeCache.prune()`

```python
prune(max_bytes: int) -> int
```

Evict least-recently-used entries until the cache is under `max_bytes`; returns how many.

#### `ComputeCache.clear()`

```python
clear() -> None
```

---

## `mlpilot.mci.estimate`

<sub>Source: [`mlpilot/mci/estimate.py`](https://github.com/DataSpoof/dataspoof-mlpilot/blob/main/mlpilot/mci/estimate.py)</sub>

Predictive compute: how long, how much memory, how much storage, what it costs, whether it will run out
of memory, and how good the model will be, before the real job starts.

```python
estimate_frame("events/*.parquet")            # rows, in-memory size, does it fit, stream or distribute?
estimate_training(df, spec, target="churn")   # time per epoch, peak RAM / VRAM, OOM risk, batch that fits, cost
lc = learning_curve(fit, df, target="churn")  # pilot fits on growing samples -> expected metric at full size
lc.predict(len(df)), lc.rows_for(0.88)
```

Nothing is guessed from rules of thumb when it can be measured: file metadata and a sample read give
memory, a few real training steps on the target device give time and activation memory, and pilot fits
give the quality trend. Every estimate lists its assumptions, and ranges are given where the method is
uncertain (early stopping, extrapolation).

### `price_per_hour()`

```python
def price_per_hour(*, cpus: float=0, ram_gb: float=0, gpus: int=0) -> float
```

List-price estimate (USD / hour); override with AC_PRICE_VCPU, AC_PRICE_GB, AC_PRICE_GPU.

### class `FrameEstimate`

```python
class FrameEstimate:
```

| Field | Type | Default |
|---|---|---|
| `rows` | `int` | required |
| `columns` | `int` | required |
| `disk_bytes` | `int` | required |
| `memory_bytes` | `int` | required |
| `working_set_bytes` | `int` | required |
| `available_ram` | `int` | required |
| `fits` | `bool` | required |
| `recommendation` | `str` | required |
| `dtype_savings` | `float \| None` | required |
| `assumptions` | `list` | `list()` |

#### `FrameEstimate.summary()`

```python
summary() -> str
```

### `estimate_frame()`

```python
def estimate_frame(source, *, sample_rows: int=20000, working_factor: float=3.0) -> FrameEstimate
```

Size of a table in memory and how to process it. `source`: a DataFrame, a file, a directory or a glob.

### class `TrainingEstimate`

```python
class TrainingEstimate:
```

| Field | Type | Default |
|---|---|---|
| `parameters` | `int` | required |
| `static_bytes` | `int` | required |
| `activation_bytes_per_sample` | `int` | required |
| `peak_bytes` | `int` | required |
| `device` | `str` | required |
| `device_free_bytes` | `int \| None` | required |
| `oom_risk` | `str` | required |
| `max_batch_size` | `int \| None` | required |
| `seconds_per_epoch` | `float` | required |
| `seconds_range` | `tuple` | required |
| `cost_range_usd` | `tuple` | required |
| `data_wait_share` | `float \| None` | required |
| `assumptions` | `list` | `list()` |

#### `TrainingEstimate.summary()`

```python
summary() -> str
```

### `estimate_training()`

```python
def estimate_training(data, spec=None, *, target: str | None=None, device: str | None=None, steps: int=4, hourly_price: float | None=None, **overrides) -> TrainingEstimate
```

Measure a few real training steps of `spec` on `device` and extrapolate to the full run.

### class `LearningCurve`

```python
class LearningCurve:
```

| Field | Type | Default |
|---|---|---|
| `metric` | `str` | required |
| `higher_is_better` | `bool` | required |
| `points` | `list` | required |
| `params` | `dict` | required |
| `time_exponent` | `float` | required |

#### `LearningCurve.predict()`

```python
predict(rows: int) -> float
```

#### `LearningCurve.interval()`

```python
interval(rows: int) -> tuple
```

A range for the prediction: the fitted curve vs the trend of the last two pilots.

#### `LearningCurve.seconds()`

```python
seconds(rows: int) -> float
```

#### `LearningCurve.rows_for()`

```python
rows_for(threshold: float) -> int | None
```

Rows needed to reach `threshold` on the fitted curve (None if it plateaus below it).

#### `LearningCurve.to_dict()`

```python
to_dict() -> dict
```

### `fit_curve()`

```python
def fit_curve(points: list, higher_is_better: bool=True) -> tuple[dict, float]
```

Fit m(n) = a -/+ b * n^-c through (rows, metric) points, and seconds ~ n^p.

### `learning_curve()`

```python
def learning_curve(fit_and_score, data, target: str, *, sizes=(0.1, 0.2, 0.4), holdout: float=0.2, max_rows: int | None=None, metric: str='auc', higher_is_better: bool=True, seed: int=0) -> LearningCurve
```

Pilot fits on growing samples. `fit_and_score(train_df, holdout_df) -> metric value`.

---

## `mlpilot.mci.ledger`

<sub>Source: [`mlpilot/mci/ledger.py`](https://github.com/DataSpoof/dataspoof-mlpilot/blob/main/mlpilot/mci/ledger.py)</sub>

The compute ledger: every allocation decision, what was predicted and what actually happened.

The allocator (`mlpilot.mci.allocate`) writes one record per computation it runs. The
`OutcomeModel` reads them back to correct the next predictions:

* **bias**: how far the built-in prior for this kind of action (stage and model family) was off on
  similar data, as a shrunk, similarity-weighted average of past residuals;
* **runtime**: the same for the log of the time taken, which learns this machine's speed;
* **failure risk**: a Beta prior updated by past failures of the same kind of action;
* **calibration**: how often outcomes landed inside the predicted ranges. Ranges are widened (or
  narrowed) until about 80% of past outcomes fall inside the 80% range.

Similarity is a kernel on the data's size and width, the task and the metric, so a record from a
10,000-row binary problem counts fully for another one and much less for a 2-million-row regression.

A ledger is a JSON-lines file you can read, diff and version (`path=`, or `AC_COMPUTE_LEDGER`);
without a path it lives in memory for one session.

### class `Prediction`

```python
class Prediction:
```

What an action is expected to do. `score` is on the allocator's normalised scale (higher is
better), `seconds` is the median time and `seconds_logsd` the spread of its log.

| Field | Type | Default |
|---|---|---|
| `score` | `float` | required |
| `score_sd` | `float` | required |
| `seconds` | `float` | required |
| `seconds_logsd` | `float` | required |
| `p_fail` | `float` | `0.03` |
| `notes` | `list` | `list()` |

#### `Prediction.mean_seconds` *(property)*

```python
mean_seconds: float
```

#### `Prediction.seconds_quantile()`

```python
seconds_quantile(z: float) -> float
```

#### `Prediction.to_dict()`

```python
to_dict() -> dict
```

### class `ComputeLedger`

```python
class ComputeLedger:
```

Append-only record of compute decisions (JSON lines). `path=None` keeps it in memory, unless
`AC_COMPUTE_LEDGER` names a file.

**Constructor**

```python
ComputeLedger(path: str | os.PathLike | None=None)
```

#### `ComputeLedger.from_records()` *(classmethod)*

```python
from_records(records) -> 'ComputeLedger'
```

An in-memory ledger holding `records` (decisions kept somewhere else, a database say).

#### `ComputeLedger.append()`

```python
append(record: dict) -> None
```

#### `ComputeLedger.records()`

```python
records() -> list[dict]
```

#### `ComputeLedger.outcomes()`

```python
outcomes() -> list[dict]
```

Records of computations that ran (they have an `actual`).

#### `ComputeLedger.calibration()`

```python
calibration() -> dict
```

How good the predictions have been: the share of outcomes inside the predicted 80% ranges
(score and time), the typical runtime error, and the failure rate.

### `similarity()`

```python
def similarity(a: dict, b: dict) -> float
```

Kernel weight between two data contexts (1 = same kind of problem).

### class `OutcomeModel`

```python
class OutcomeModel:
```

Corrects an action's prior `Prediction` with what the ledger has seen.

**Constructor**

```python
OutcomeModel(ledger: ComputeLedger, *, shrink: float=3.0, min_calibration: int=8)
```

#### `OutcomeModel.adjust()`

```python
adjust(key: dict, ctx: dict, prior: Prediction) -> tuple[Prediction, dict]
```

`(corrected prediction, what was learned)`. `key` selects comparable past actions
(stage, family and how much the prior had to go on); residuals are measured against the priors
those actions had, so corrections don't compound.

---

## `mlpilot.mci.planner`

<sub>Source: [`mlpilot/mci/planner.py`](https://github.com/DataSpoof/dataspoof-mlpilot/blob/main/mlpilot/mci/planner.py)</sub>

Goal-driven execution: say what you want, compare how it could run, approve one, compare the result.

```python
goal = Goal(target="churn", metric="auc", threshold=0.88, budget_usd=10, time_limit_s=7200)
plans = plan_goal(df, goal)                  # pilots on samples; nothing big runs yet
print(plans.summary())
Plan                quality (expected)   time        cost    memory   meets goal
gbm-cpu   [best]    auc 0.912-0.918      ~4 min      $0.03   1.2 GB   yes
deep-learning       auc 0.894-0.905      ~19 min     $0.12   0.9 GB   yes
linear-baseline     auc 0.861            ~20 s       $0.00   0.6 GB   no: below 0.88
res = execute(plans.recommended, df)         # the real run, with predicted vs actual
```

Each candidate is measured, not assumed:

* **quality**: pilot fits on growing samples, a learning curve extrapolated to the full data, as a range;
* **time**: the pilots' runtime scaled by the fitted exponent (and the AutoML time budget it will get);
* **memory**: the data's in-memory size and working set (`estimate_frame`), plus the model's
  measured footprint for deep learning;
* **cost**: time x the hourly price of the hardware the plan uses.

A plan is recommended when it is expected to meet the goal within the budget, the time limit and the
memory; among those, the cheapest wins (ties: the better expected quality). The explanation lists every
check and assumption, so a person can disagree before anything expensive runs.

### class `Goal`

```python
class Goal:
```

| Field | Type | Default |
|---|---|---|
| `target` | `str` | required |
| `metric` | `str` | `'auto'` |
| `threshold` | `float \| None` | `None` |
| `budget_usd` | `float \| None` | `None` |
| `time_limit_s` | `float \| None` | `None` |
| `max_memory_gb` | `float \| None` | `None` |
| `hourly_price` | `float \| None` | `None` |
| `pilot_seconds` | `float` | `60.0` |

### class `ExecutionPlan`

```python
class ExecutionPlan:
```

| Field | Type | Default |
|---|---|---|
| `name` | `str` | required |
| `title` | `str` | required |
| `engine` | `str` | required |
| `config` | `dict` | required |
| `hardware` | `str` | required |
| `expected_metric` | `tuple` | required |
| `expected_seconds` | `float` | required |
| `expected_cost_usd` | `float` | required |
| `memory_gb` | `float` | required |
| `checks` | `dict` | required |
| `feasible` | `bool` | required |
| `reasons` | `list` | `list()` |
| `curve` | `dict \| None` | `None` |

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
| `goal` | `Goal` | required |
| `task` | `str` | required |
| `metric` | `str` | required |
| `rows` | `int` | required |
| `plans` | `list` | required |
| `recommended` | `ExecutionPlan \| None` | required |
| `data` | `dict` | required |
| `seconds` | `float` | required |

#### `PlanSet.summary()`

```python
summary() -> str
```

#### `PlanSet.to_dict()`

```python
to_dict() -> dict
```

### `plan_goal()`

```python
def plan_goal(data, goal: Goal, *, candidates: list[str] | None=None, seed: int=0, log=None) -> PlanSet
```

Pilot every candidate on samples and predict how each would do on the full data.

### class `ExecutionResult`

```python
class ExecutionResult:
```

| Field | Type | Default |
|---|---|---|
| `plan` | `str` | required |
| `model` | `object` | required |
| `metric` | `str` | required |
| `actual_metric` | `float` | required |
| `expected_metric` | `tuple` | required |
| `seconds` | `float` | required |
| `expected_seconds` | `float` | required |
| `cost_usd` | `float` | required |
| `expected_cost_usd` | `float` | required |
| `met_goal` | `bool \| None` | required |

#### `ExecutionResult.summary()`

```python
summary() -> str
```

#### `ExecutionResult.to_dict()`

```python
to_dict() -> dict
```

### `execute()`

```python
def execute(plan: ExecutionPlan, data, goal: Goal | None=None, *, metric: str | None=None, seed: int=0) -> ExecutionResult
```

Run an approved plan on the full data and score it on the pilots' holdout, against the prediction.

---

## `mlpilot.mci.profiler`

<sub>Source: [`mlpilot/mci/profiler.py`](https://github.com/DataSpoof/dataspoof-mlpilot/blob/main/mlpilot/mci/profiler.py)</sub>

Where does a workflow spend its time, CPU, memory and I/O, and why?

```python
prof = Profiler("churn")
with prof.stage("load"):
    df = pl.read_parquet("events.parquet")
with prof.stage("features", rows=df.height):
    X = build_features(df)
print(prof.report().summary())
```

    stage      wall    share  cpu%   peak RAM   read    written  kind
    load       41.2s   71%    9%     +3.1 GB    18 GB   0        io-bound
    features   12.0s   21%    97%    +0.4 GB    0       0        cpu-bound
    -> "load" takes 71% of the time and is I/O-bound: read only the columns you need (Parquet
       projection), filter at scan time, or cache the result (mlpilot.mci.ComputeCache).

For each stage it measures wall and CPU time, CPU utilisation across cores, the peak resident memory
above the stage's start (sampled in the background), bytes read and written by the process, and peak GPU
memory when PyTorch has CUDA. Each stage is classified (cpu-bound, io-bound, memory-heavy, waiting,
gpu-bound) and the report says what to do about the bottleneck. `profile_pipeline` does the same for
each step of an MLPilot `Pipeline`. `functions=True` adds the hottest Python functions of each stage
(cProfile).

### class `StageStats`

```python
class StageStats:
```

| Field | Type | Default |
|---|---|---|
| `name` | `str` | required |
| `wall_s` | `float` | required |
| `cpu_s` | `float` | required |
| `cpu_pct` | `float` | required |
| `cores_used` | `float` | required |
| `peak_rss_delta` | `int` | required |
| `read_bytes` | `int` | required |
| `write_bytes` | `int` | required |
| `gpu_peak` | `int \| None` | required |
| `rows` | `int \| None` | required |
| `kind` | `str` | required |
| `hot_functions` | `list` | `list()` |

#### `StageStats.rows_per_s` *(property)*

```python
rows_per_s: float | None
```

### class `ProfileReport`

```python
class ProfileReport:
```

| Field | Type | Default |
|---|---|---|
| `name` | `str` | required |
| `stages` | `list` | required |
| `total_wall_s` | `float` | required |
| `machine` | `dict` | required |

#### `ProfileReport.bottleneck` *(property)*

```python
bottleneck: StageStats | None
```

#### `ProfileReport.advice()`

```python
advice() -> list[str]
```

#### `ProfileReport.summary()`

```python
summary() -> str
```

#### `ProfileReport.to_dict()`

```python
to_dict() -> dict
```

### class `Profiler`

```python
class Profiler:
```

**Constructor**

```python
Profiler(name: str='workflow', *, sample_interval: float=0.02, functions: bool=False)
```

#### `Profiler.stage()`

```python
stage(name: str, *, rows: int | None=None)
```

#### `Profiler.wrap()`

```python
wrap(fn=None, *, name: str | None=None)
```

Decorator: profile every call of `fn` as a stage.

#### `Profiler.report()`

```python
report() -> ProfileReport
```

### `profile_pipeline()`

```python
def profile_pipeline(pipeline, df, *, mode: str='fit', functions: bool=False) -> tuple[object, ProfileReport]
```

Run an MLPilot `Pipeline` (`fit` or `transform`) with one profiled stage per step.
