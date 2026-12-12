"""The MLPilot 100GB Challenge: machine learning without a GPU, measured.

Runs the same workloads on MLPilot and on baselines, each in its own process under the *same* hard memory
limit (a watchdog kills any process tree whose RSS goes over it), and records for every run: status, wall
time, CPU time, peak RAM, disk bytes read and written, throughput, model quality, cost and - for MLPilot -
failure recovery (a training run killed half-way, then resumed from its checkpoint).

    python -m mlpilot.zerogpu.challenge generate --size 10GB --out bench/data10
    python -m mlpilot.zerogpu.challenge run --data bench/data10 --memory 4GB --workers 4 --out bench/results

or ``mlpilot zerogpu challenge ...``. Results are JSON plus a Markdown report that lists the hardware, the
dataset, the configuration and every number, including the runs that failed. Configurations in
:data:`MATRIX` that were not run are reported as not run: no number is extrapolated.

Workloads: ``profile`` (full statistics), ``aggregate`` (group-by), ``dedupe`` (write the data without
duplicates), ``train`` (fraud model, AUC on a holdout), ``score`` (batch inference to Parquet) and
``recovery``. Systems: ``mlpilot``, ``pandas``, ``polars`` (eager), ``duckdb`` (SQL workloads only).
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

from ..bigdata.memory import format_size, parse_size

__all__ = ["MATRIX", "SYSTEMS", "WORKLOADS", "generate_transactions", "render_report", "run_challenge"]

MATRIX = [("10GB", "4GB"), ("50GB", "8GB"), ("100GB", "16GB"), ("500GB", "32GB"), ("1TB", "64GB")]
WORKLOADS = ("profile", "aggregate", "dedupe", "train", "score", "recovery")
SYSTEMS = ("mlpilot", "pandas", "polars", "duckdb")
_SQL_ONLY = {"duckdb": {"profile", "aggregate", "dedupe"}}
TARGET = "is_fraud"


# ----------------------------------------------------------------------------------------------- data
def generate_transactions(out_dir, *, size="1GB", seed: int = 0, rows_per_file: int = 4_000_000, chunk_rows: int = 500_000,
                          row_group_rows: int = 131_072, duplicate_rate: float = 0.005) -> dict:
    """Synthetic card transactions with a learnable fraud signal, written as Parquet until ``size`` on disk.

    Columns: an identifier, a timestamp, amounts, a high-cardinality merchant id (500,000 values, part of the
    signal), low-cardinality categories, counts and distances with missing values, a constant column, and
    ``is_fraud`` (~1.5 % positive). ``duplicate_rate`` of rows are exact copies of earlier rows."""
    import polars as pl
    import pyarrow.parquet as pq
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    target = parse_size(size)
    rng = np.random.default_rng(seed)
    cats = [f"cat_{i:02d}" for i in range(18)]
    cat_risk = rng.normal(0, 0.6, len(cats))
    countries = [f"C{i:02d}" for i in range(40)]
    c_p = rng.dirichlet(np.full(40, 0.6))
    channels = ["pos", "online", "atm", "mobile"]
    ch_risk = np.array([-0.4, 0.5, 0.2, 0.3])
    written, rows, files, file_rows = 0, 0, 0, 0
    writer = None
    t0 = time.perf_counter()
    start = np.datetime64("2025-01-01T00:00:00")
    while written < target:
        n = chunk_rows
        merchant = np.minimum(rng.zipf(1.3, n), 500_000) - 1
        m_risk = ((merchant * 2654435761) % 1000) / 1000.0
        cat = rng.integers(0, len(cats), n)
        ctry = rng.choice(len(countries), n, p=c_p)
        ch = rng.integers(0, 4, n)
        amount = rng.lognormal(3.5, 1.2, n)
        avg30 = amount * rng.lognormal(0, 0.5, n)
        secs = rng.integers(0, 365 * 86400, n)
        hour = (secs // 3600) % 24
        dist = rng.exponential(20, n)
        foreign = rng.random(n) < 0.08
        tx24 = rng.poisson(2, n)
        age = rng.integers(0, 4000, n).astype(np.float64)
        dev = rng.random(n)
        z = (-5.2 + 0.9 * np.log1p(amount / avg30) + 1.1 * foreign + 0.015 * np.minimum(dist, 200) + 0.7 * ((hour < 5) | (hour > 22))
             + cat_risk[cat] + ch_risk[ch] + 0.12 * tx24 + 1.6 * (m_risk > 0.97) - 0.0002 * age + 0.8 * (dev < 0.05))
        fraud = rng.random(n) < 1 / (1 + np.exp(-z))
        df = pl.DataFrame({
            "transaction_id": np.arange(rows, rows + n, dtype=np.int64),
            "ts": (start + secs.astype("timedelta64[s]")).astype("datetime64[us]"),
            "amount": np.round(amount, 2), "avg_amount_30d": np.round(avg30, 2),
            "merchant_id": pl.Series([f"M{m:06d}" for m in merchant]),
            "merchant_category": pl.Series(np.array(cats)[cat]), "country": pl.Series(np.array(countries)[ctry]),
            "channel": pl.Series(np.array(channels)[ch]),
            "card_age_days": np.where(rng.random(n) < 0.02, np.nan, age),
            "txn_last_24h": tx24.astype(np.int32), "distance_km": np.where(rng.random(n) < 0.03, np.nan, np.round(dist, 2)),
            "is_foreign": foreign, "device_score": np.where(rng.random(n) < 0.01, np.nan, dev),
            "schema_version": np.full(n, "v1"), TARGET: fraud.astype(np.int8)})
        df = df.with_columns(pl.col("card_age_days").fill_nan(None), pl.col("distance_km").fill_nan(None),
                             pl.col("device_score").fill_nan(None))
        k = int(n * duplicate_rate)
        if k:
            idx = rng.integers(0, n, k)
            df = pl.concat([df, df[idx]]).sample(fraction=1.0, shuffle=True, seed=int(rng.integers(1 << 31)))
        tbl = df.to_arrow()
        if writer is None:
            path = out / f"part-{files:05d}.parquet"
            writer = pq.ParquetWriter(path, tbl.schema, compression="zstd")
            files += 1
            file_rows = 0
        writer.write_table(tbl, row_group_size=row_group_rows)
        rows += df.height
        file_rows += df.height
        if file_rows >= rows_per_file:
            writer.close()
            writer = None
        written = sum(p.stat().st_size for p in out.glob("*.parquet"))
    if writer is not None:
        writer.close()
    total = sum(p.stat().st_size for p in out.glob("*.parquet"))
    meta = {"rows": rows, "files": files, "bytes": total, "size": format_size(total), "seed": seed, "seconds": round(time.perf_counter() - t0, 1),
            "target": TARGET, "duplicate_rate": duplicate_rate}
    (out / "_dataset.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return meta


# ----------------------------------------------------------------------------------------------- workers
def _features_eager(df):
    """Baseline featurisation for pandas / Polars runs (numeric columns, category codes, no high-card column)."""
    import polars as pl
    if not isinstance(df, pl.DataFrame):
        df = pl.from_pandas(df)
    num = ["amount", "avg_amount_30d", "card_age_days", "txn_last_24h", "distance_km", "device_score"]
    X = df.select([pl.col(c).cast(pl.Float64).fill_null(-1) for c in num]
                  + [pl.col(c).cast(pl.Categorical).to_physical().cast(pl.Float64) for c in ("merchant_category", "country", "channel")]
                  + [pl.col("is_foreign").cast(pl.Float64), pl.col("ts").dt.hour().cast(pl.Float64)]).to_numpy()
    return X


def _auc(y, p) -> float:
    from sklearn.metrics import roc_auc_score
    return float(roc_auc_score(y, p))


def _worker(system: str, workload: str, data: str, memory: str, workers: int, scratch: str, resume: bool, fail_after: int | None) -> dict:
    out: dict = {"system": system, "workload": workload}
    scratch_p = Path(scratch)
    scratch_p.mkdir(parents=True, exist_ok=True)
    files = sorted(str(p) for p in Path(data).glob("*.parquet"))
    if system == "mlpilot":
        from . import Engine
        eng = Engine("adaptive", max_memory=memory, max_disk="50GB", workers=workers, spill_dir=scratch_p / "spill",
                     checkpoint_dir=scratch_p / "ckpt", measure_disk=False)
        if workload == "profile":
            p = eng.profile(data, TARGET, level="full")
            out.update(rows=p.rows, columns=len(p.columns), duplicates=p.duplicates)
        elif workload == "aggregate":
            df = eng.aggregate(data, ["merchant_category", "country"], {"amount": ["sum", "avg", "max"], "*": ["count"]})
            out.update(groups=df.height)
        elif workload == "dedupe":
            r = eng.dedupe(data, str(scratch_p / "dedupe.parquet"))
            out.update(rows=r.rows_in, duplicates=r.duplicates, method=r.method)
        elif workload in ("train", "recovery"):
            kw: dict = {}
            if workload == "recovery":
                # one fixed plan, so the resumed run finds the crashed run's checkpoint whatever the timings say
                eng = Engine("streaming", max_memory=memory, max_disk="50GB", workers=workers, spill_dir=scratch_p / "spill",
                             checkpoint_dir=scratch_p / "ckpt", measure_disk=False)
                ps = eng.plan(data, TARGET, algorithm="sgd_logistic", pilot=False)
                kw = {"plan": ps}
                if fail_after is not None and fail_after < 0:     # auto: half-way through the first pass
                    fail_after = max(2, int((ps.profile.rows or 0) / max(1, ps.get().batch_rows) / 2))
            r = eng.fit(data, TARGET, resume=resume, _fail_after_batches=fail_after, early_stopping=1, pilot_rows=30_000, **kw)
            out.update(auc=r.metrics.get("auc"), plan=r.plan.name, rows=r.rows_read, engine_peak=r.peak_rss, resumed=r.resumed,
                       passes=r.passes)
            r.model.save(scratch_p / "model")
        elif workload == "score":
            from .engine import ZeroGPUModel
            model = ZeroGPUModel.load(scratch_p / "model")
            eng.predict(model, data, output=str(scratch_p / "scores.parquet"), keep=["transaction_id"])
            import pyarrow.parquet as pq
            out.update(rows=pq.ParquetFile(scratch_p / "scores.parquet").metadata.num_rows)
        return out
    if system == "duckdb":
        import duckdb
        con = duckdb.connect()
        con.execute(f"SET memory_limit='{int(parse_size(memory) * 0.8 / 1e6)}MB'")
        con.execute(f"SET temp_directory='{str(scratch_p / 'duck').replace(chr(92), '/')}'")
        con.execute(f"SET threads={workers}")
        tbl = f"read_parquet({[f.replace(chr(92), '/') for f in files]!r})"
        if workload == "profile":
            res = con.execute(f"SUMMARIZE SELECT * FROM {tbl}").fetchall()
            out.update(columns=len(res))
        elif workload == "aggregate":
            res = con.execute(f"SELECT merchant_category, country, sum(amount), avg(amount), max(amount), count(*) FROM {tbl} GROUP BY 1, 2").fetchall()
            out.update(groups=len(res))
        elif workload == "dedupe":
            con.execute("SET preserve_insertion_order=false")
            dst = str(scratch_p / "dedupe.parquet").replace("\\", "/")
            con.execute(f"COPY (SELECT DISTINCT * FROM {tbl}) TO '{dst}' (FORMAT parquet)")
            out.update(rows=(con.execute(f"SELECT count(*) FROM read_parquet('{dst}')").fetchone() or (0,))[0])
        return out
    # eager baselines: the whole dataset in memory
    if system == "pandas":
        import pandas as pd
        df = pd.concat([pd.read_parquet(f) for f in files], ignore_index=True)
    else:
        import polars as pl
        df = pl.concat([pl.read_parquet(f) for f in files])
    out["rows"] = len(df)
    if workload == "profile":
        if system == "pandas":
            df.describe(include="all")  # type: ignore[call-arg]
            df.nunique()
        else:
            df.describe()
            df.select([__import__("polars").col(c).n_unique() for c in df.columns])
    elif workload == "aggregate":
        if system == "pandas":
            g = df.groupby(["merchant_category", "country"]).agg(s=("amount", "sum"), m=("amount", "mean"), x=("amount", "max"), n=("amount", "size"))
        else:
            import polars as pl
            g = df.group_by(["merchant_category", "country"]).agg(pl.col("amount").sum(), pl.col("amount").mean().alias("m"),
                                                                   pl.col("amount").max().alias("x"), pl.len())
        out["groups"] = len(g)
    elif workload == "dedupe":
        d = df.drop_duplicates() if system == "pandas" else df.unique()
        (d.to_parquet if system == "pandas" else d.write_parquet)(str(scratch_p / "dedupe.parquet"))
        out["duplicates"] = int(len(df) - len(d))
    elif workload in ("train", "score"):
        from sklearn.ensemble import HistGradientBoostingClassifier
        X = _features_eager(df)
        y = np.asarray(df[TARGET]).astype(int)
        del df
        n = len(X)
        hold = np.random.default_rng(0).random(n) < 0.1
        model = HistGradientBoostingClassifier(max_iter=200, random_state=0).fit(X[~hold], y[~hold])
        out["auc"] = _auc(y[hold], model.predict_proba(X[hold])[:, 1])
        if workload == "score":
            model.predict_proba(X)
    return out


# ----------------------------------------------------------------------------------------------- harness
def _run_one(system, workload, data, memory, workers, scratch, *, resume=False, fail_after=None, timeout=6 * 3600) -> dict:
    import psutil
    limit = parse_size(memory)
    res_file = Path(scratch) / f"{system}-{workload}{'-resume' if resume else ''}.json"
    res_file.unlink(missing_ok=True)
    cmd = [sys.executable, "-m", "mlpilot.zerogpu.challenge", "_worker", "--system", system, "--workload", workload, "--data",
           str(data), "--memory", memory, "--workers", str(workers), "--scratch", str(scratch), "--result", str(res_file)]
    if resume:
        cmd.append("--resume")
    if fail_after:
        cmd += ["--fail-after", str(fail_after)]
    env = dict(os.environ, PYTHONIOENCODING="utf-8")
    t0 = time.perf_counter()
    log_path = res_file.with_suffix(".log")
    log_path.parent.mkdir(parents=True, exist_ok=True)
    log_fh = open(log_path, "wb")  # noqa: SIM115 - closed after wait(); a file never blocks the way a full pipe can
    proc = subprocess.Popen(cmd, stdout=log_fh, stderr=subprocess.STDOUT, env=env)
    p = psutil.Process(proc.pid)
    peak = 0
    io_r = io_w = 0
    cpu = 0.0
    killed = False
    seen: dict = {}
    while proc.poll() is None:
        rss = 0
        try:
            for q in [p, *p.children(recursive=True)]:
                try:
                    rss += q.memory_info().rss
                    io = q.io_counters()
                    ct = q.cpu_times()
                    seen[q.pid] = (io.read_bytes, io.write_bytes, ct.user + ct.system)
                except (psutil.Error, AttributeError):
                    pass
        except psutil.Error:
            pass
        peak = max(peak, rss)
        if rss > limit:
            killed = True
            for q in [*p.children(recursive=True), p]:
                try:
                    q.kill()
                except psutil.Error:
                    pass
            break
        if time.perf_counter() - t0 > timeout:
            proc.kill()
            break
        time.sleep(0.1)
    proc.wait()
    log_fh.close()
    log = log_path.read_bytes().decode("utf-8", "replace")
    wall = time.perf_counter() - t0
    io_r = sum(v[0] for v in seen.values())
    io_w = sum(v[1] for v in seen.values())
    cpu = sum(v[2] for v in seen.values())
    rec = {"system": system, "workload": workload + ("-resume" if resume else ""), "wall_s": round(wall, 2), "cpu_s": round(cpu, 1),
           "peak_rss": peak, "read_bytes": io_r, "write_bytes": io_w, "memory_limit": limit, "exit_code": proc.returncode}
    if killed:
        rec.update(status="out of memory (killed at the limit)")
    elif proc.returncode != 0:
        tail = [ln for ln in log.strip().splitlines() if ln.strip()][-1:] or ["no output"]
        rec.update(status="failed", error=tail[0][-300:])
    else:
        got = json.loads(res_file.read_text(encoding="utf-8"))
        rec.update(status="ok", **{k: v for k, v in got.items() if k not in ("system", "workload")})   # keep "-resume"
    return rec


def _hardware(scratch) -> dict:
    import psutil

    from .resources import resource_profile
    r = resource_profile(Path(scratch) / "probe", measure_disk=True, gpus=True)
    return {"cpu": platform.processor() or platform.machine(), "logical_cpus": r.cpus, "physical_cpus": r.physical_cpus,
            "ram": format_size(psutil.virtual_memory().total), "os": f"{platform.system()} {platform.release()}",
            "python": platform.python_version(), "disk_free": format_size(r.disk_free),
            "disk_write": f"{format_size(r.disk_write_bps or 0)}/s", "disk_read": f"{format_size(r.disk_read_bps or 0)}/s (may include OS cache)",
            "gpus": [g["name"] for g in r.gpus] or "none"}


def run_challenge(data, *, memory: str = "4GB", workers: int = 4, systems=SYSTEMS, workloads=WORKLOADS, out_dir="challenge-results",
                  price_per_cpu_hour: float | None = None) -> dict:
    """Run every (system, workload) pair under ``memory`` and write ``results.json`` and ``REPORT.md`` to ``out_dir``."""
    from ..mci.estimate import price_per_hour
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    scratch = out / "scratch"
    meta_path = Path(data) / "_dataset.json"
    meta = json.loads(meta_path.read_text()) if meta_path.exists() else {
        "bytes": sum(p.stat().st_size for p in Path(data).glob("*.parquet"))}
    price = price_per_cpu_hour if price_per_cpu_hour is not None else price_per_hour(cpus=1)
    runs = []
    for system in systems:
        for wl in workloads:
            if system in _SQL_ONLY and wl not in _SQL_ONLY[system]:
                continue
            if wl == "recovery" and system != "mlpilot":
                continue
            sys_scratch = scratch / system
            if wl == "score" and system == "mlpilot" and not (sys_scratch / "model").exists():
                runs.append(_run_one(system, "train", data, memory, workers, sys_scratch))
            if wl == "recovery":
                import shutil
                shutil.rmtree(sys_scratch / "ckpt", ignore_errors=True)
                crash = _run_one(system, "recovery", data, memory, workers, sys_scratch, fail_after=-1)
                crash["status"] = "crashed as injected" if crash["status"] == "failed" and "injected" in crash.get("error", "") else crash["status"]
                runs.append(crash)
                runs.append(_run_one(system, "recovery", data, memory, workers, sys_scratch, resume=True))
                continue
            runs.append(_run_one(system, wl, data, memory, workers, sys_scratch))
            if wl == "dedupe":
                (sys_scratch / "dedupe.parquet").unlink(missing_ok=True)
    for r in runs:
        r["cost_usd"] = round(r["cpu_s"] / 3600 * price, 6) if r.get("cpu_s") else None
        r["throughput_mb_s"] = round(meta["bytes"] / 1e6 / r["wall_s"], 1) if r["status"] == "ok" and r["wall_s"] else None
    result = {"dataset": {**meta, "path": str(data)}, "memory_limit": memory, "workers": workers, "price_per_cpu_hour": price,
              "hardware": _hardware(scratch), "runs": runs, "matrix": [{"dataset": d, "ram": m} for d, m in MATRIX],
              "date": time.strftime("%Y-%m-%d")}
    (out / "results.json").write_text(json.dumps(result, indent=2, default=str), encoding="utf-8")
    (out / "REPORT.md").write_text(render_report(result), encoding="utf-8")
    import shutil
    shutil.rmtree(scratch, ignore_errors=True)
    return result


def render_report(result: dict) -> str:
    d, hw = result["dataset"], result["hardware"]
    lines = ["# MLPilot 100GB Challenge - results", "",
             f"Run on {result['date']}. Same hard memory limit for every system: a watchdog kills a process tree whose RSS "
             f"goes over **{result['memory_limit']}**.", "",
             "## Hardware", "", "| | |", "|---|---|"]
    lines += [f"| {k.replace('_', ' ')} | {v} |" for k, v in hw.items()]
    lines += ["", "## Dataset", "",
              f"{d.get('size', format_size(d['bytes']))} of Parquet (zstd), {d.get('rows', '?'):,} rows, {d.get('files', '?')} files, "
              f"synthetic card transactions (`generate_transactions`, seed {d.get('seed', 0)}), "
              f"{100 * d.get('duplicate_rate', 0):.1f}% duplicate rows, target `{TARGET}`." if isinstance(d.get("rows"), int) else
              f"{format_size(d['bytes'])} of Parquet.",
              "", f"Workers: {result['workers']}. Cost = CPU seconds x ${result['price_per_cpu_hour']:.4f} per vCPU-hour.", "",
              "## Results", "",
              "| System | Workload | Status | Wall time | CPU time | Peak RAM | Read | Written | Throughput | Quality | Cost |",
              "|---|---|---|---:|---:|---:|---:|---:|---:|---|---:|"]
    for r in result["runs"]:
        q = f"AUC {r['auc']:.4f}" if r.get("auc") is not None else ""
        lines.append(f"| {r['system']} | {r['workload']} | {r['status']} | {r['wall_s']:.1f} s | {r['cpu_s']:.0f} s | "
                     f"{format_size(r['peak_rss'])} | {format_size(r['read_bytes'])} | {format_size(r['write_bytes'])} | "
                     f"{'' if r.get('throughput_mb_s') is None else str(r['throughput_mb_s']) + ' MB/s'} | {q} | "
                     f"{'' if r.get('cost_usd') is None else '$' + format(r['cost_usd'], '.4f')} |")
    lines += ["", "## Benchmark matrix", "", "| Dataset | Machine RAM | Accelerator | Status |", "|---|---|---|---|"]
    for m in result["matrix"]:
        lines.append(f"| {m['dataset']} | {m['ram']} | CPU | not run in this report |")
    lines += ["", "Notes: read / written bytes are the process tree's I/O counters (they include the OS cache on reads "
              "where the platform reports it). Baselines use the libraries' defaults; pandas and Polars load the whole "
              "dataset (their eager APIs), DuckDB runs SQL workloads only. No number in this report is extrapolated.", ""]
    return "\n".join(lines)


def main(argv=None):
    ap = argparse.ArgumentParser(prog="mlpilot zerogpu challenge", description="the MLPilot 100GB Challenge")
    sub = ap.add_subparsers(dest="cmd", required=True)
    g = sub.add_parser("generate", help="write the synthetic transactions dataset")
    g.add_argument("--size", default="1GB")
    g.add_argument("--out", required=True)
    g.add_argument("--seed", type=int, default=0)
    r = sub.add_parser("run", help="run the workloads and write results.json + REPORT.md")
    r.add_argument("--data", required=True)
    r.add_argument("--memory", default="4GB")
    r.add_argument("--workers", type=int, default=4)
    r.add_argument("--systems", default=",".join(SYSTEMS))
    r.add_argument("--workloads", default=",".join(WORKLOADS))
    r.add_argument("--out", default="challenge-results")
    w = sub.add_parser("_worker")
    for a in ("--system", "--workload", "--data", "--memory", "--scratch", "--result"):
        w.add_argument(a, required=True)
    w.add_argument("--workers", type=int, default=4)
    w.add_argument("--resume", action="store_true")
    w.add_argument("--fail-after", type=int, default=None)
    a = ap.parse_args(argv)
    if a.cmd == "generate":
        print(json.dumps(generate_transactions(a.out, size=a.size, seed=a.seed), indent=2))
    elif a.cmd == "run":
        res = run_challenge(a.data, memory=a.memory, workers=a.workers, systems=a.systems.split(","),
                            workloads=a.workloads.split(","), out_dir=a.out)
        print(render_report(res))
    else:
        rec = _worker(a.system, a.workload, a.data, a.memory, a.workers, a.scratch, a.resume, a.fail_after)
        Path(a.result).write_text(json.dumps(rec, default=str), encoding="utf-8")


if __name__ == "__main__":
    main()
