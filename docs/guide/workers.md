# Compute workers

The Hub is the control plane; work runs on clusters. A job submitted to a cluster other than the
Hub's own (`local`) waits in that cluster's queue until a **worker** claims it. This covers:

* training jobs;
* batch scoring jobs;
* the runs a schedule dispatches;
* retraining started by an incident.

```bash
export AC_HUB_URL=https://hub.example.com
export AC_HUB_TOKEN=...            # a service account with the data_scientist role
mlpilot hub worker --workspace team --cluster train-gpu-cluster
```

## What a worker does

* **Heartbeat:** every 30 seconds it sends its hardware (GPUs with free memory, the CPU) and CPU,
  GPU, memory and disk use. The cluster's panel in **Compute → Clusters** lists its workers and
  whether they are online.
* **Claim:** it takes the oldest queued job of its cluster. A claim is a compare-and-set, so two
  workers never take the same job.
* **Run:**

  | Job | What runs |
  |---|---|
  | training (with a spec) | `mlpilot.dl.train` on the job's dataset; epoch curves go to the job's experiment run, the best checkpoint, manifest and history become run artifacts, and with `register_as` the model becomes a registry version |
  | AutoML retraining | AutoML on the dataset, registered as a new version |
  | batch scoring | predictions in batches, saved as a new dataset |
  | anything with a `command` (e.g. an ETL step from a schedule) | the command, with the schedule's timeout and its output streamed into the job's logs; only on workers started with `--allow-commands` |

* **Report:** while it runs, it sends progress, records, metrics and log lines. The reply says when
  the job was paused or cancelled, and the worker stops at the next epoch or batch.
* **Finish:** the job ends `completed` (with its output) or `failed` (with the error).

**Cost.** For each job, the cluster's hourly rate times its run time, scaled to the share of the
cluster it asked for: its GPUs out of the cluster's GPUs, or one node. GPU hours and core hours are
recorded with it. Compute spend, the Jobs screen and the experiments studio use these figures.

## Kubernetes

```bash
mlpilot hub worker --workspace team --cluster gpu-pool --backend kubernetes \
    --image registry.example.com/mlpilot:2.5 --namespace ml --token-secret mlpilot-worker-token
```

With `--backend kubernetes`, the worker turns each job it claims into a Kubernetes **Job**, applied
with `kubectl`. The pod runs `mlpilot hub run-job <id>`, which reports to the Hub like any worker.
The Job:
* requests the CPU and memory, and `nvidia.com/gpu` when the job asked for GPUs;
* tolerates GPU taints;
* runs as non-root, with no privilege escalation and all capabilities dropped;
* reads the token from a Secret;
* has a deadline from the job's timeout;
* is cleaned up a day after it finishes.

Run the worker itself as a Deployment with a service account allowed to create Jobs in the namespace.

## Training without a worker

Jobs with no cluster, or on the `local` cluster, run in the Hub process at once (in a thread that
calls back to the Hub as the submitting user, with a token revoked afterwards). This suits small
models and demos. Use GPU clusters and workers for real training.

## Automated retraining

**Remediate** on a drift incident retrains the affected model on the newest version of its training
data:
* a model from a training job is retrained with the same spec;
* an AutoML model with a recorded training dataset is re-fitted by AutoML with the same algorithm.

The new version is registered at stage `dev` and goes through the usual promotion approvals.

## The protocol

Any process that speaks it can be a worker:

| Call | |
|---|---|
| `POST /api/compute/clusters/{id}/heartbeat` | `{worker, devices, version, backend}` |
| `POST /api/compute/clusters/{id}/metrics` | utilization points |
| `POST /api/compute/clusters/{id}/claim` | `{worker, kinds}` → a job (or 204: nothing queued) |
| `GET /api/compute/jobs/{id}/claimed` | the full description of a running job (for pods) |
| `POST /api/compute/jobs/{id}/progress` | `{progress, records_done, step, metrics, log}` → `{status}` |
| `POST /api/compute/jobs/{id}/finish` | `{status: completed / failed, output_uri, metrics, error, manifest}` |

**Not built yet:**
* automatically re-queueing a job whose worker died mid-run (today it stays `running` until someone
  cancels it);
* spot or preemptible instance handling;
* scaling a cluster to zero.
