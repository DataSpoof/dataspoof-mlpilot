# Data Science Workspace

The **Workspace** section of the [Console](console.md) is where data scientists work day to day:
notebooks, a SQL editor, a Python console, a data explorer and the experiments studio, all on the
workspace's own datasets and signed in as the user.

## Notebooks

**Workspace → Notebooks** creates a notebook (blank, or with cells that load and profile a dataset)
or imports an `.ipynb`. Each notebook runs on its own IPython kernel on the Hub. Kernels start with
the Hub's interpreter, so `mlpilot` and its dependencies are there, and every kernel starts with two
names ready:

* `hub`, a `HubClient` signed in as you, with your role;
* `ws`, the workspace's name.

```python
df = hub.dataset(ws, "transactions")                     # the newest version, as Polars
hub.sql(ws, "select segment, avg(amount) from transactions group by 1")
with hub.run(ws, name="baseline", params={"lr": 0.1}) as run:     # into the notebook's experiment
    for epoch in range(10):
        run.log(metrics={"loss": loss}, step=epoch)               # metric history -> curves
    run.log(metrics={"auc": auc})
    run.artifact("confusion.png", png_bytes)                      # stored with the run
hub.register(ws, "churn-model", model, run_id=run.id, metrics={"auc": auc})
```

Runs are tagged with the notebook they came from (and the git commit, when the code is in a
repository).

**Editing:**
* **Shift+Enter** runs a cell and moves on; **Ctrl+Enter** runs it; **Tab** completes from the live
  kernel; **Ctrl+S** saves, and notebooks also save themselves.
* **Interrupt**, **Restart** and **Shut down** control the kernel.
* Outputs include text, tables, images and errors with tracebacks.
* HTML outputs (DataFrames, reports) render in a sandboxed frame where no script can run.

### Turning kernels on

Notebook kernels run code on the Hub machine, so they are off until an operator turns them on:

```bash
AC_HUB_NOTEBOOKS=1 mlpilot hub serve
```

| Setting | Default | |
|---|---|---|
| `AC_HUB_NOTEBOOK_DIR` | `./hub-notebooks` | kernels' working directories (one per workspace and user) |
| `AC_HUB_MAX_KERNELS` | 20 | kernels on this Hub |
| `AC_HUB_KERNELS_PER_USER` | 5 | |
| `AC_HUB_KERNEL_IDLE` | 3600 | seconds before an idle kernel is stopped |

How kernels are contained:
* Each kernel gets a short-lived token of its user, and the token is revoked when the kernel stops.
* Hub secrets (`AC_HUB_ADMIN_TOKEN`, `AC_HUB_SECRET_KEY`, `AC_HUB_OIDC_CLIENT_SECRET`) are removed from
  kernels' environments.
* On Linux and macOS, kernels talk to the Hub over Unix sockets in their own directory.

Run the Hub in a container or a dedicated node pool when notebooks are on. With kernels off,
notebooks can still be created, edited, imported and exported.

## SQL editor

**Workspace → SQL Editor** queries the workspace's datasets with SQL (DuckDB): each dataset is a
table named after it, at its newest version (quote names with hyphens: `"daily-churn-score"`).
* Only the datasets a query names are loaded.
* File and network access are then switched off, so a query can't read the Hub's disk.
* Results are capped at 1,000 rows in the editor (10,000 through the API) and download as CSV.
* Each query is audited, and long queries are interrupted after `AC_HUB_SQL_TIMEOUT` seconds (60).

## Python console

**Workspace → Python Console** is an interactive session (a kernel of its own) with `hub` and `ws`
ready, history on ↑ / ↓ and completion on Tab.

## Data explorer

**Workspace → Data Explorer** covers a dataset in one screen:
* every column's distribution;
* column details (type, missing values, statistics, most common values);
* a Pearson correlation heatmap;
* scatter plots coloured by a category;
* group-by aggregates.

Datasets larger than 200,000 rows are explored on a uniform sample (the page says so). **Open in a
notebook** starts a notebook on the dataset.

## Experiments

**Workspace → Experiments** lists every experiment and its runs: parameters, metrics, status, cost,
and where each run came from (notebook, git commit, compute job).

* **Sorting:** runs are sorted by the primary metric. Lower-is-better metrics (loss, RMSE, MAE, error)
  are handled.
* **Compare:** tick up to ten runs and press **Compare**:
  - metrics side by side (best highlighted);
  - the parameters that differ;
  - metric curves over steps;
  - artifacts, cost, duration and code version.
* **Reproduce:** the file icon shows a run's reproducibility manifest:
  - code version, parameters, metrics;
  - dataset versions with their fingerprints;
  - the compute job and its configuration;
  - artifact checksums and the models registered from it;
  - the steps to reproduce it. A training job can be re-run as is.

API: `POST /api/runs/{id}/metrics` (history), `POST /api/runs/{id}/artifacts?name=…` (files),
`GET /api/runs/{id}/manifest`, `GET /api/workspaces/{ws}/console/experiments/compare?ids=…`.
