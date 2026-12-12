# Load testing

`mlpilot loadtest` measures a model endpoint (or the Hub) under load and checks it against SLOs. It
exits with code 1 when one fails, so it can gate a release in CI.

```bash
mlpilot serve churn-model --port 8000 &
mlpilot loadtest http://127.0.0.1:8000/predict -X POST -d @row.json \
    --rate 500 --duration 60 --concurrency 64 \
    --p95-ms 50 --p99-ms 120 --max-error-rate 0.001 --min-rps 480 --out load.json
```

What the summary looks like (illustrative numbers):

```
POST http://127.0.0.1:8000/predict: 30,012 requests in 60.0s (500.2/s, target 500/s)
  errors 0.000%
  latency ms  p50 6.1  p90 9.8  p95 12.4  p99 21.0  max 48.3
  PASS  latency p95 ms: 12.4 (limit 50)
  ...
```

* **Open model** (`--rate`): requests are scheduled at a fixed rate and their latency is measured
  from the *scheduled* start. A server that falls behind therefore shows its queueing delay instead of
  hiding it (no "coordinated omission"). Use it for SLOs.
* **Closed model** (no `--rate`): `--concurrency` connections send back to back. Use it to find the
  maximum throughput.
* Each worker thread keeps one connection alive. A warm-up second isn't counted.
* The JSON report has:
  - throughput and error rate (errors by status or exception);
  - latency percentiles: response time and time on the wire;
  - a per-second timeline;
  - the SLO verdicts.

From Python:

```python
from mlpilot.deploy.loadtest import load_test
rep = load_test(url, method="POST", body={"records": [row]}, rate=500, duration=60,
                slo={"p95_ms": 50, "error_rate": 0.001})
print(rep.summary()); assert rep.passed
```

**What it is not:** a distributed load generator. One machine with Python threads drives a few
thousand requests per second. For more, run it from several machines and add up the reports, or use a
dedicated tool. Results depend on where they're measured: record them against the deployment you
certify, with its real hardware, replicas and network.
