# Compute intelligence

`mlpilot.mci` measures, skips, predicts and plans before you spend compute. Where it can measure, it
does: an estimate is based on a sample, a pilot run or a few real training steps, and lists its
assumptions. The Hub uses the same code for goal-driven execution, estimates before a job runs, cost
attribution and a model's business value.

| Question | In Python | In the Console |
|---|---|---|
| Where does my workflow spend time, and why? | `Profiler`, `profile_pipeline` | – |
| Can I skip work that hasn't changed? | `ComputeCache` | – |
| Will it fit in memory? How long will training take, and what will it cost? | `estimate_frame`, `estimate_training` | **Compute → Jobs → Submit Job → Deep learning training → Estimate** |
| How good will the model get with this data? | `learning_curve` | – |
| What's the cheapest way to reach my target? | `Goal`, `plan_goal`, `execute` | **Intelligent Execution** |
| Where should the next bit of compute go, and when should I stop? | `allocate`, `Utility`, `ComputeLedger` | **Intelligent Execution → Allocate compute** |
| Who spent the money, and what's wasted? | – | **Compute → Cost & Usage** |
| What is the model worth, and should I retrain? | – | **Monitoring → Model Monitoring → Business Value & Retraining** |
| Which runs taught me nothing? Which parameters matter? | – | **Workspace → Experiments** |

## Profile a workflow

```python
from mlpilot.mci import Profiler, profile_pipeline

prof = Profiler("nightly-features")
with prof.stage("load", rows=len(df)):
    df = load()
with prof.stage("features"):
    feats = build_features(df)
print(prof.report().summary())
```

Each stage records wall time, CPU use, peak memory growth and bytes read and written. It is then
classified as cpu-bound, single-core, io-bound, memory-heavy, waiting, gpu-bound or short. The report
names the bottleneck and gives advice for its kind: a single-core stage, for example, is told to
parallelise with Polars, joblib or `mlpilot.bigdata`. `profile_pipeline(pipeline, df)` runs an MLPilot
`Pipeline` with one stage per step, and `Profiler(functions=True)` adds each stage's hottest Python
functions.

## Skip work that hasn't changed

```python
from mlpilot.mci import ComputeCache

cache = ComputeCache(".mlpilot-cache")

@cache.cached
def expensive_features(df, window=30):
    ...

out = cache.fit_transform(pipeline, df)     # reuses the longest unchanged prefix of the pipeline
cache.stats()                                # hits, misses, seconds saved, bytes on disk
```

A cached result is keyed by the function's code (constants and names included), its arguments by
content and an optional `version`. Changing the data, an argument or the function body changes the key.
`fit_transform` stores each step's fitted state as the pipeline's own JSON, so step 5 of 8 changing
means steps 1–4 are loaded and only 5 onwards run. Frames are stored as Parquet, arrays as `.npy` and
plain values as JSON. Other objects are pickled, so keep the cache directory private to you.
`cache.prune(max_bytes)` evicts the least recently used entries.

## Estimate before running

```python
from mlpilot.mci import estimate_frame, estimate_training

estimate_frame("s3://lake/events/*.parquet").summary()
# rows, memory in RAM, working set, fits / stream / distributed, what optimize_dtypes would save

est = estimate_training(df, target="churn", architecture="ft_transformer", epochs=30, batch_size=256)
est.peak_bytes, est.oom_risk, est.max_batch_size, est.seconds_range, est.cost_range_usd
```

`estimate_training` runs a few real training steps on the device and measures the static memory
(weights, gradients, optimiser state), the activation memory per sample and the time per step. From
these it predicts peak memory at the batch size, the out-of-memory risk, the largest batch that fits,
and time and cost. The time is a range: the low end assumes early stopping at the first chance, the high
end runs every epoch. `data_wait_share` says how much of a step goes to preparing the batch.

In the Hub, **Estimate** in the training dialog (or `POST /api/workspaces/{ws}/training-jobs/estimate`)
measures on a sample of the dataset (5,000 rows by default) and scales to the full row count. The price
is the chosen cluster's share. A remote cluster's GPU isn't measured from the Hub, and the result says
so.

## Plan from a goal

```python
from mlpilot.mci import Goal, plan_goal, execute

goal = Goal(target="churn", metric="auc", threshold=0.85, budget_usd=5, time_limit_s=1800)
plans = plan_goal(df, goal)
print(plans.summary())
result = execute(plans.recommended, df, goal)
result.summary()          # actual metric, time and cost next to the predicted ones
```

`plan_goal` pilots each candidate on growing samples of the data: a linear baseline, gradient boosting,
and deep learning when PyTorch is installed (on the GPU when PyTorch can use one). It fits a learning
curve and extrapolates to the full training set. For each plan it predicts:

- quality, as a range that includes the holdout's own sampling noise;
- time, scaled from the pilots;
- cost, at the machine's list price or `hourly_price`;
- memory.

Each constraint is checked as met, maybe met or not met. The recommendation is the cheapest plan that
meets every constraint, with its reasons. When no plan fits, the curve says how many rows the threshold
would need.

**Intelligent Execution** in the Console does the same in the Hub (`POST /api/workspaces/{ws}/goals`).
**Run this plan** (`POST /api/compute/jobs/{plan_job}/approve`) runs the chosen plan as a real job:
AutoML for the AutoML plans, a training job for deep learning. The job registers the model, and the
screen shows the prediction next to the result. If the result falls outside the predicted range, the
screen says so and by how much.

## Decide where compute goes

`plan_goal` compares a few complete plans once. `allocate` decides one computation at a time: at every
step it runs whatever is expected to be worth more than it costs, and stops when nothing is.

```python
from mlpilot.mci import Utility, allocate

res = allocate(df, "churn", budget_usd=2.0,
               utility=Utility(usd_per_point=300),      # +0.01 AUC is worth $3 to you
               ledger="~/.mlpilot/compute.jsonl")        # what it learns carries over to the next run
print(res.summary())
res.predict(new_rows)
```

```
Spent $0.26 of $2.00 (3.1s of compute) in 5 decisions. Stopped: nothing left is worth its cost.
Best: lightgbm (all rows), validation auc 0.8065, test auc 0.8058 (baseline 0.5000).
 #  action                          predicted auc   actual   time pred/actual   value   info   cost    net
 1  train lightgbm on 100% of rows  0.656-0.912     0.8065   1.1s / 0.5s        $5.51   $0.00  $0.15   +$5.36
 2  train hist_gradient_boosting …  0.765-0.838     0.7828   0.4s / 1.1s        $0.16   $0.08  $0.06   +$0.18
 …
```

**What it can do next**, across the lifecycle:

- train each model family on 10%, 30% or all of the training rows;
- add date features;
- run another tuning round for a family with a full model;
- blend the best models of different families;
- run your own steps.

Pass your own steps as `Action`s:

- `Action("dedupe", stage="data", transform=fn)`: a data or feature step. It's fitted on the training
  split, and kept only if the best model, refitted on the new data, beats its own validation score by
  more than half the split's noise.
- `Action("my_model", stage="train", fit=fn)`: a model of your own.

`prior_gain` and `prior_seconds` are your first guesses for an action's effect and time; the ledger
corrects them.

**How it values a computation.** For each candidate it predicts a range for the score, the time and
the chance of failure. These come from learning curves over the runs so far, and from the ledger of
past decisions. Then:

- **Direct value** is the expected improvement over the best model so far, `E[max(0, score − best)]`,
  times what a point of the metric is worth, times the chance it doesn't fail. The spread used here
  leaves out the validation split's own sampling noise, so a rerun that would only *look* better isn't
  paid for.
- **Information value** applies to small-sample runs. It's how much a cheap look improves the decision
  about the expensive full run: the expected net value of deciding after the look, less that of
  deciding now. The calculation is exact for the `max(0, …)` shape of these values. So on a slow or
  expensive machine the allocator looks before it leaps, and on a cheap one it goes straight to the
  full run.
- **Cost** is the expected time times the machine's price, plus `usd_per_wait_hour` if waiting costs
  you.

It runs the action with the highest **net value** (direct value + information value − cost).

**When it stops.** It stops when:

- no remaining action is worth its cost;
- the budget or time limit can't cover even the pessimistic time of any action;
- or `max_steps` is reached.

Tuning rounds are sized to what the budget can still pay for, and stop between trials. A single model
fit isn't interrupted, so the last step can overshoot by its own prediction error. The stop reason
says by how much and why.

Without `usd_per_point`, the whole budget is taken to be worth +0.02 of the metric. For RMSE and MAE a
point is a reduction of 1.0 in the error. The metric is AUC for binary targets, accuracy for
multiclass and R² for regression, unless you choose `accuracy`, `f1`, `rmse` or `mae`. Decisions use
a validation split; the reported quality comes from a separate test split, so selecting among many
candidates doesn't flatter the result.

**The ledger closes the loop.** Every decision is one JSON line, with:

- the context (task, metric, rows, columns, machine);
- the action;
- the prior and the corrected prediction;
- the value calculation and the alternatives it beat;
- what actually happened.

The next run's predictions are corrected from it:

- **score and time bias:** for the same kind of action (stage, model family, and how much the prior
  had to go on), weighted by how similar the data is, and shrunk towards the prior while there are few
  records;
- **failure risk:** a Beta prior updated by past failures;
- **calibration:** ranges are widened, or narrowed, until about 80% of past outcomes fall inside the
  80% range.

`ComputeLedger(path).calibration()` reports how well the predictions have held up. Without `ledger=`,
the file named by `AC_COMPUTE_LEDGER` is used, or else the ledger lives in memory for one session.

**In the Hub.** **Intelligent Execution → Allocate compute** in the Console runs an allocation as a
job (`POST /api/workspaces/{ws}/allocations`):

- **The request:** a dataset, a target, a budget and/or time limit, what +0.01 of the metric is worth,
  the machine price, and the model families.
- **While it runs:** decisions appear as they're made, each with its reason, the predicted range and
  time next to what happened, and its net value (value + information − cost). The spend climbs
  towards the budget.
- **The workspace's ledger:** every past allocation's decisions, which each new allocation learns
  from. The side panel shows how well its predictions have held up.
- **Train and register:** approving `best` (`POST /api/compute/jobs/{id}/approve` with
  `{"plan": "best"}`) trains the winning model families with AutoML on all the data and registers
  the model. Its score is then shown against the allocation's expectation. AutoML does its own
  preprocessing, so a data step the allocation kept isn't replayed; the screen says so.

A time correction learned from one record is capped at about ×12. A run that stalled because another
job held the CPU therefore can't make every later prediction slow.

**Keep the result.** `res.save("model/")` writes the chosen model in AutoML's format, with its tuned
settings and kept MLPilot steps; `mlpilot.load_model` reads it back. A step given as a plain function, or
a model given as `fit=`, can't be saved, and `res.exportable` says so. From the command line:
`mlpilot allocate data.csv --target churn --budget 1 --worth 3 --save model/` (the ledger defaults to
`~/.mlpilot/compute-ledger.jsonl`). In an orchestration goal, `trainer: allocate` trains with the
allocator instead of AutoML.

**Limits.**
- Lookahead is one step: a small-sample run counts what it tells about the full run, and a full run
  counts the first tuning round it unlocks; nothing looks further ahead.
- The built-in actions cover tabular supervised learning. Other stages enter as your own `Action`s.
- The default prices are list prices. Set `usd_per_hour` for your hardware.

## Where the money goes

**Compute → Cost & Usage** (`GET /api/workspaces/{ws}/console/costs?days=30`) attributes the recorded
cost of every job to its project, user, experiment, cluster and job type. Jobs with no project are
reported as a share, so unattributed spend is visible.

It also lists waste:

- **Idle clusters:** running, under 10% average CPU over 24 hours, with no jobs. The cost per day is the
  waste.
- **Over-sized clusters:** the 95th-percentile CPU over 7 days is under 40%. The screen suggests a node
  count that keeps it near 65% busy and the saving per day.

The page also projects the month's spend from the period's daily rate.

## What a model is worth

Set what the model's decisions are worth with
`PUT /api/workspaces/{ws}/models/{name}/business`, or **Set values** on the Model Monitoring screen:

- the value of a correct positive (for example, a churner kept by a retention offer);
- the cost of a false positive (an offer given to someone who'd have stayed);
- the cost of a false negative (a churner missed);
- the predictions per day (default: the production deployment's request rate);
- the horizon within which retraining must pay back.

`GET .../value` turns the validated confusion matrix into value per prediction and per day. When
monitoring reports live precision and recall (`model:<name>` points), it recomputes the value for each
day, and the drop from the validated value is the loss per day.

Retraining is advised when its cost pays back within the horizon. The cost is the model's last training
job; failing that, the job that trained this version; failing that, the median of the workspace's recent
training jobs. The screen says which it used. **Retrain now** (`POST .../models/{name}/retrain`)
retrains on the newest version of the training data: with the same spec for a training job, otherwise
AutoML with the same algorithm. The result is registered as a new version.

Business value needs a binary classifier whose confusion matrix is recorded in the version's details.
MLPilot's AutoML models record it when they are registered with a holdout.

## Experiment insights

The Experiments screen reports:

- **Repeated runs:** runs whose parameters, data fingerprints and git commit exactly match an earlier
  run, so nothing new was learned. It shows the compute they cost, and the cost of failed runs.
- **What moved the metric:** with 8 or more runs whose parameters differ, a random forest from the
  parameters to the primary metric, with permutation importance. It gives the share of the metric's
  explained variation for each parameter. Parameters near 0% can be fixed to save search time.

Runs logged with `HubClient` also record their environment as `env.*` tags: Python, the platform, and
the installed versions of the packages that change results (numpy, polars, scikit-learn, LightGBM,
XGBoost, PyTorch and others). **Compare** highlights the ones that differ between runs, and the run's
reproducibility manifest lists them.
