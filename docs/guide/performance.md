# Performance & reliability

The Console page **Monitoring → Performance & Reliability** (`/performance`) has four tabs. Each one also has an API.

| Tab | What it answers |
|---|---|
| Performance Doctor | Where does a prediction spend its time, and what would make it faster? |
| Reliability | Is each endpoint meeting its targets? How many servers will it need, and what does it cost? |
| GPUs | Which GPUs are busy or idle, and is a workspace using more than its share? |
| Private LLM | Is the language model on our own server up, and how fast is it? |

## Performance Doctor

The Doctor times a deployed model on records from its own training data, at 1, 10, 100 and 1,000 records per request. It splits each request into three stages:

- **JSON to table**: turning the request into a table;
- **preprocessing**: encoding and scaling;
- **model**: the estimator itself.

From those timings it fits a fixed cost per request and a cost per record. Then it names the bottleneck and lists recommendations, each with the evidence behind it:

| Recommendation | When | What applying it does |
|---|---|---|
| Send records in batches | The fixed cost per request is large next to the cost per record | Nothing to apply: change the caller |
| Fast scoring | ONNX Runtime gives the same answers and is faster | Switches the endpoint to ONNX Runtime |
| Preprocessing | Encoding takes most of the time | Advice on the encoders |
| Payload | JSON parsing dominates | Advice on the request format |
| Model size | A forest with many trees | Retrain with fewer trees; check the leaderboard first |
| Regression | This version is over 20% slower than the previous one for one record | Check it meets its target before promoting it |

For a dataset, the Doctor finds columns stored in types larger than they need (for example Int64 for numbers 0–50) and empty or constant columns.

### Applying a fix

**Approve & apply** is the approval. It is recorded in the audit log with the person who clicked it, and the change is measured again. Applying fast scoring needs the deploy permission; on a production deployment, the production-deploy permission.

- **Fast scoring** converts the model to ONNX and checks it against the original on up to 2,000 records:
  - classification: at least 99.9% of predicted classes the same, and probabilities within 0.002;
  - regression: differences within 0.1% of the target's spread.

  It only switches when both checks pass and ONNX is at least 15% faster. The ONNX file is stored with the Hub's checksummed artifacts and tied to the model version. A new version, or a file that fails its checksum, falls back to the original model. So does any error while scoring. **Turn off** switches back at once.
- **Smaller column types** saves a new version of the dataset; the old version is kept. Whole numbers and text keep their values exactly. Decimal columns change to Float32 only when every value keeps all of its digits.

```bash
curl -X POST -H "Authorization: Bearer $TOKEN" https://hub/api/deployments/<id>/doctor
curl -X POST -H "Authorization: Bearer $TOKEN" -H "Content-Type: application/json" \
     -d '{"target": "deployment", "id": "<id>", "action": "fast_scoring"}' https://hub/api/doctor/apply
curl -X DELETE -H "Authorization: Bearer $TOKEN" https://hub/api/deployments/<id>/fast-scoring
```

In Python:

```python
from mlpilot.mci.doctor import diagnose_model, diagnose_dataset
from mlpilot.deploy.fastscore import accelerate

report = diagnose_model(model, sample_frame)          # timings, bottleneck, recommendations
report, onnx_bytes = accelerate(model, sample_frame)  # onnx_bytes is None unless it matches and is faster
```

### Benchmarks in CI

`mlpilot bench compare` compares two saved benchmark files and exits with 1 when something got slower. Use it as a CI gate:

```bash
mlpilot bench compare baseline.json current.json --tolerance 0.10 --noise-floor-ms 0.5
```

A benchmark counts as slower only when it is over the tolerance (10%) **and** the difference is bigger than both the noise floor and two standard deviations. Make the files with `mlpilot.mci.bench.run_benchmark` and `save`.

## Reliability: SLOs and error budgets

Each live deployment has two targets, called service level objectives (SLOs):

- **Availability**: the share of requests that don't fail. The default is 99.5%.
- **Latency**: the share of successful requests faster than a limit. The default is 99% under 300 ms.

Both are measured over a window, 30 days by default. Set them per deployment on the Reliability tab, or with `PUT /api/deployments/{id}/slo`:

```json
{"latency_ms": 300, "latency_target": 0.99, "availability_target": 0.995, "window_days": 30}
```

The **error budget** is the number of failures the target allows. For example, 0.5% of a month's requests may fail at 99.5%. **Burn rate** is how fast that budget is being spent: at 1×, it lasts exactly the window. The Hub checks four windows (5 minutes, 30 minutes, 1 hour and 6 hours) and warns in two cases:

- **Burning fast**: over 14.4× in both the last hour and the last 5 minutes. At that pace, 2% of a month's budget goes in an hour.
- **Burning slowly**: over 6× in both the last 6 hours and the last 30 minutes.

Waiting for both windows avoids alerting on a single bad minute. When the scheduler is on (`AC_HUB_SCHEDULER=1`), deployments with targets you have set raise an alert under **Alerts & Incidents** when they burn fast or use up the budget. Each kind is raised at most once an hour.

**Capacity** looks at the busiest minute in the last 14 days and the time one request takes. From those it gives how many servers keep peak use under 60%, and, if traffic is growing, roughly how many days until one more server is needed. Set `AC_HUB_REPLICAS` to the number of Hub servers you run.

**Cost per 1,000 requests** needs `AC_HUB_SERVER_COST_PER_HOUR` (and `AC_HUB_CURRENCY`, default INR). The servers' cost is shared between deployments by the time each spent scoring.

**Unusual hours** lists hours in the last 3 days whose p95 latency was far from the usual, judged by a robust (median-based) score.

## GPUs

The GPUs tab reads the Hub machine's NVIDIA GPUs through `nvidia-smi`:

- utilisation, memory, temperature and power;
- the processes using each GPU.

It samples once a minute: when the page is open, and on the scheduler. GPUs that stayed under 5% busy are flagged **idle**, with their cost per hour when the cluster has one. GPUs that stayed over 90% are flagged **saturated**. Workers on GPU machines report their GPUs with each heartbeat; they are listed with their cluster.

**GPU quota.** A workspace admin can cap how many GPUs the workspace's training jobs use at once:

```bash
curl -X PUT -H "Authorization: Bearer $TOKEN" -H "Content-Type: application/json" \
     -d '{"gpus": 4}' https://hub/api/workspaces/<ws>/gpu-quota
```

A training job that would go over the cap is refused with 429 and the numbers. Running, queued and paused jobs on GPU clusters count; CPU jobs never do. On Kubernetes, the job's GPU count also becomes its `nvidia.com/gpu` limit.

## Private LLM

AutoBI's questions in plain language and the Doctor's explanations can use a language model on your own server, so no data leaves your network. Any server with the OpenAI-compatible API works. The kit in `deploy/llm/` runs one of two:

- **vLLM** on a GPU (with prefix caching on);
- **Ollama** on a CPU.

```bash
docker compose -f deploy/llm/docker-compose.yml --profile gpu up -d     # or --profile cpu
```

Then set these on the Hub and restart it:

| Variable | Meaning |
|---|---|
| `AC_LLM_URL` | e.g. `http://10.0.0.5:8000/v1` |
| `AC_LLM_MODEL` | The served model name. Default: the first one the server lists |
| `AC_LLM_API_KEY` | When the server needs one. It can be a secret reference |
| `AC_LLM_REQUIRE_PRIVATE=1` | Refuses any URL outside private networks |
| `AC_LLM_TIMEOUT`, `AC_LLM_CACHE_SIZE` | Request timeout; how many answers are cached (identical prompts at temperature 0 are answered from the cache) |

The Private LLM tab shows whether the server is reachable and private. Platform admins can also:

- **benchmark** it: time to first token (p50/p95), time between tokens, tokens per second for one request and for all together, and whether a repeated prompt start gets faster (prefix caching);
- **try a prompt**.

See `deploy/llm/README.md` for which model fits which GPU.

## AutoPilot runs that survive a restart

When the Hub stops in the middle of an AutoPilot run, the run resumes when the Hub starts again. Steps that had finished are reused, so only the step it was in is redone. The scheduler checks for such runs too.

- A run is resumed at most twice (`AC_HUB_AUTOPILOT_MAX_RESUMES`). After that, or with `AC_HUB_AUTOPILOT_RESUME=0`, it is marked failed and the error names the step it was in.
- With several Hub servers, the server running a run renews a heartbeat in its run folder. If the heartbeat is older than `AC_HUB_RUN_STALE_SECONDS` (180), another server takes the run over. This needs the run folders on shared storage. Only one server takes a given run: they agree through a database lease.

## Limits

- Fast scoring covers scikit-learn pipelines and models that convert to ONNX: linear models, trees, forests and gradient boosting. Models that don't convert keep the original path, and **Approve & apply** reports why.
- One Hub server scores one request at a time per model. Batching requests is usually the biggest gain.
- A resumed run redoes the whole step it was in. Within the AutoML step, that means every candidate.
- GPU figures come from `nvidia-smi`; AMD and Intel GPUs are not read yet.
