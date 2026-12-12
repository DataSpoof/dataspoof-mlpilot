# ZeroGPU benchmark

Measured results of the [MLPilot 100GB Challenge](../guide/zerogpu.md#the-mlpilot-100gb-challenge) harness.
Every number on this page comes from a `results.json` written by `mlpilot zerogpu challenge run`. Nothing is
extrapolated, and the rows of the benchmark matrix that haven't been run are marked as such.

!!! warning "Scale of what was measured"
    The largest run so far is **1 GB of Parquet (28.6 million rows) under a 1.5 GB memory limit**, on a laptop.
    The data was about 4x larger than the memory limit once loaded (pandas and Polars need roughly 6 GB for it).
    The 10 GB to 1 TB rows of the matrix have **not** been run yet. This page makes no claim about them.

## Hardware

| | |
|---|---|
| CPU | Intel Core, family 6 model 165 (10th gen), 6 physical / 12 logical cores |
| RAM | 17.1 GB installed; **0.7 to 3.5 GB free during the run** (a WSL virtual machine held ~8 GB) |
| Disk | SSD, 4.7 GB free; measured 153 MB/s write, 1.5 GB/s read (the read figure includes the OS cache) |
| GPU | NVIDIA GeForce GTX 1650, **not used** (every run is CPU only) |
| OS / Python | Windows 11, Python 3.13 |

## Dataset and settings

```bash
mlpilot zerogpu challenge generate --size 1GB --out tx1g
mlpilot zerogpu challenge run --data tx1g --memory 1.5GB --workers 2 --out results-1g
```

* 1.0 GB of Parquet (zstd), 28,642,500 rows in 8 files: synthetic card transactions (seed 0), a learnable fraud
  signal, a high-cardinality merchant id, and exactly 142,500 injected duplicate rows (0.5 %).
* The same hard limit for every system: a watchdog kills any process tree whose RSS goes over 1.5 GB.
* Each system runs in a fresh process. Baselines use the libraries' defaults: pandas and Polars load the data with
  their eager APIs, and DuckDB runs the SQL workloads only.
* Cost = CPU seconds x $0.0425 per vCPU-hour: MLPilot's default list price (`mlpilot.mci.estimate`, override with
  `AC_PRICE_VCPU`).

## Results (2026-12-05)

| System | Workload | Status | Wall time | Peak RAM | SSD read | SSD written | Quality | Cost |
|---|---|---|---:|---:|---:|---:|---|---:|
| MLPilot | profile (full: sketches, one pass) | ok | 37.4 s | 1.2 GB | 1.2 GB | 49.6 MB | | $0.0009 |
| MLPilot | aggregate (group-by) | ok | 6.5 s | 268 MB | 225 MB | 0 | | $0.0001 |
| MLPilot | dedupe (Bloom filter) | ok | 86.7 s | 724 MB | 1.1 GB | 999 MB | 142,767 removed | $0.0012 |
| MLPilot | train (adaptive) | ok | 85.8 s | 1.1 GB | 1.0 GB | 10.2 MB | AUC 0.7329 | $0.0013 |
| MLPilot | score (all rows) | ok | 172.2 s | 666 MB | 1.1 GB | 337 MB | | $0.0035 |
| MLPilot | train, crash injected half-way | crashed as injected | 60.9 s | 888 MB | 1.8 GB | 717 MB | | $0.0009 |
| MLPilot | ... resumed from the checkpoint | ok | 181.3 s | 902 MB | 3.5 GB | 3.7 GB | AUC 0.7192 | $0.0030 |
| pandas | profile, aggregate, dedupe, train, score | out of memory, all five | 4.9 to 6.4 s | killed | | | | |
| Polars | profile, aggregate, dedupe, train, score | out of memory, all five | 4.9 to 6.9 s | killed | | | | |
| DuckDB | profile (SQL summary) | ok | 51.5 s | 314 MB | 1.1 GB | 0 | | $0.0011 |
| DuckDB | aggregate | ok | 4.3 s | 266 MB | 227 MB | 0 | | $0.0001 |
| DuckDB | dedupe (exact, spills) | ok | 67.8 s | 1.5 GB | 4.4 GB | 4.4 GB | 142,500 removed | $0.0010 |

What the numbers say:

* **pandas and Polars can't load this data in 1.5 GB**, so every workload was killed within seconds. That's the
  expected failure for eager, load-everything APIs, not a defect in those libraries. Their killed processes show
  1.51 to 1.87 GB peaks because the watchdog samples RSS and a process can overshoot between two samples.
* **DuckDB is the strongest baseline.** It ran every SQL workload. Its aggregate is faster than MLPilot's (4.3 s vs
  6.5 s). Its exact dedupe finished at the edge of the limit (1.49 GB peak) and wrote 4.4 GB of spill. It doesn't
  train models, which is outside what DuckDB is for.
* **MLPilot ran every workload under the limit**, including training, scoring and crash recovery.
* **Dedupe accuracy:** the exact answer is 142,500 duplicates (DuckDB). MLPilot's Bloom filter removed 142,767, so
  267 unique rows (0.0009 %) were wrongly dropped. That is within the filter's stated false-positive rate. The full
  profile's duplicate *estimate* (sketch based) was 148,933, which is 4.5 % high.
* **MLPilot's `auto` dedupe made the weaker choice here.** It picks exact only when an in-memory hash table would fit
  (`rows x 48 B` under half the limit), so it chose the Bloom filter. But DuckDB's exact `DISTINCT` spills to SSD, and
  in this run it was both exact and faster (67.8 s vs 86.7 s) within the same limit, at the cost of 4.4 GB of spill.
  Until the rule accounts for spilling, pass `method="exact"` when the SSD has room and no error is acceptable.
* **What the adaptive planner chose:** for `train` it picked XGBoost on a 372,948-row uniform sample (1.3 % of the
  rows) and reached AUC 0.733. The crash-and-resume workload is pinned to streaming SGD over all 28.6 M rows, so the
  resumed run finds its checkpoint whatever the timings. That run reached 0.719. On this data, a tree model on a
  sample beat a linear model on everything. The planner predicted it from its pilots, and that is why it chose the
  sample. The two AUCs come from different models and are not a recovery-quality comparison.
* **Scoring is the slowest MLPilot workload** (5.8 MB/s): it featurises and scores every row and writes 337 MB of
  scores. It is the next thing to optimise.

## Checkpoint writes: measured, then fixed

The first run showed the crash-and-resume pair writing **4.4 GB** to SSD for 1 GB of data. Small batches under the
tight limit meant a checkpoint every 20 batches, and each checkpoint carries the holdout. `fit` now also takes
`checkpoint_seconds` (default 30 s) as a floor between checkpoints. Re-measured on the same data and limit:

| Run | SSD written before | after | Wall time before | after | AUC after |
|---|---:|---:|---:|---:|---|
| train, crash injected | 716.5 MB | 130.0 MB | 60.9 s | 67.8 s | |
| resumed from the checkpoint | 3.7 GB | 389.9 MB | 181.3 s | 211.7 s | 0.7192 (unchanged) |

The wall time didn't improve: these runs were limited by CPU and memory, not by the SSD, and the machine had less
free RAM during the second run. A crash now loses at most about 30 s of work.

## Benchmark matrix

| Dataset | Machine RAM | Accelerator | Status |
|---|---|---|---|
| 1 GB | 1.5 GB limit (17 GB machine) | CPU | **run**: results above |
| 10 GB | 4 GB | CPU | not run |
| 50 GB | 8 GB | CPU | not run |
| 100 GB | 16 GB | CPU | not run |
| 500 GB | 32 GB | CPU | not run |
| 1 TB | 64 GB | CPU | not run |

To fill in a row, run the two commands above with `--size` and `--memory` from the matrix on a machine with that
much free disk (the data plus about 2x for spill and dedupe output), and add its `REPORT.md` here.
