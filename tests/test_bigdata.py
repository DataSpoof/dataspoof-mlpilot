"""mlpilot.bigdata: streaming datasets, planner, executors, jobs, pipelines, training, catalog, governance,
observability, workflows, deployment manifests and benchmarks - on small data so the suite stays fast."""

import json
import os
import shutil
from pathlib import Path

import numpy as np
import polars as pl
import pytest

import mlpilot

B = mlpilot.bigdata


@pytest.fixture(scope="module")
def lake(tmp_path_factory):
    """Hive-partitioned Parquet: month=1..3, two files each, 10k rows per file; `channel` appears in month 3."""
    root = tmp_path_factory.mktemp("lake") / "events"
    rng = np.random.default_rng(0)
    i = 0
    for month in (1, 2, 3):
        d = root / f"month={month}"
        d.mkdir(parents=True)
        for part in range(2):
            n = 10_000
            df = pl.DataFrame({"id": np.arange(i, i + n), "country": rng.choice(["IN", "US", "DE", "BR"], n),
                               "amount": rng.gamma(2.0, 50.0, n)})
            if month == 3:
                df = df.with_columns(pl.Series("channel", rng.choice(["web", "app"], n)))
            df.write_parquet(d / f"part{part}.parquet", row_group_size=2_500)
            i += n
    return root


@pytest.fixture()
def ds(lake):
    return B.load(str(lake))


# ── memory ──────────────────────────────────────────────────────────────────────

def test_sizes_and_budget():
    assert B.parse_size("1.5GB") == 1_500_000_000 and B.parse_size("1GiB") == 1024 ** 3
    assert B.parse_size(2048) == 2048 and B.parse_size(None) == 0
    assert B.format_size(3_000_000) == "3.0 MB"
    bud = B.MemoryBudget(memory_limit="1GB", workers=4)
    assert bud.limit_bytes == 10 ** 9 and bud.worker_bytes == 250_000_000 and bud.concurrency_for(100_000_000) >= 1
    assert B.resources(gpus=False)["cpus"] >= 1


def test_adaptive_batcher_spill_and_queue(tmp_path):
    bat = B.AdaptiveBatcher(target_bytes=1_000_000, initial=10_000)
    bat.observe(10_000, 10_000_000)                     # 1000 bytes / row -> ~1000 rows fit the target
    assert bat.size < 10_000
    store = B.SpillStore(tmp_path / "spill")
    k = store.put(pl.DataFrame({"a": [1, 2, 3]}))
    store.put(pl.DataFrame({"a": [4]}))
    assert store.get(k)["a"].to_list() == [1, 2, 3] and store.concat().height == 4
    q = B.BoundedQueue(max_items=1)
    q.put("x")
    with pytest.raises(Exception):
        q.put("y", timeout=0.05)                        # backpressure: the queue is full
    assert q.get() == "x"


# ── dataset ─────────────────────────────────────────────────────────────────────

def test_dataset_schema_evolution_and_partitions(ds):
    assert len(ds.files) == 6 and ds.modality == "tabular"
    sch = ds.schema()
    assert {"id", "country", "amount", "channel", "month"} <= set(sch)
    assert ds.schema_evolution().height >= 1           # `channel` added in month 3
    assert ds.count_rows() == 60_000
    parts = ds.partitions("60KB")
    assert len(parts) > 6                               # big files are split by row group
    assert sum(ds.read_partition(p).height for p in parts) == 60_000


def test_batches_unified_schema_and_pushdown(ds):
    rows = pl.concat(list(ds.batches()), how="diagonal_relaxed")
    assert rows.height == 60_000 and {"channel", "month"} <= set(rows.columns)
    assert rows.filter(pl.col("month") != "3")["channel"].null_count() == 40_000
    m2 = pl.concat(list(ds.batches(filter={"month": "2"}, columns=["id", "month"])))
    assert m2.height == 20_000 and m2["month"].unique().to_list() == ["2"]
    big = sum(b.height for b in ds.batches(filter={"amount": (">", 200.0)}, columns=["amount"]))
    assert big == rows.filter(pl.col("amount") > 200).height


def test_profile_sample_sql(ds):
    prof = ds.profile()
    row = {r["column"]: r for r in prof.to_dicts()}
    assert row["id"]["count"] == 60_000 and abs(row["id"]["approx_distinct"] - 60_000) / 60_000 < 0.05
    assert abs(row["channel"]["null_pct"] - 66.667) < 0.1
    ref = pl.concat(list(ds.batches(columns=["amount"])))["amount"]
    assert abs(row["amount"]["mean"] - ref.mean()) < 1e-6 and abs(row["amount"]["std"] - ref.std()) < 1e-6
    s = ds.sample(1000)
    assert s.height == 1000 and s["id"].n_unique() == 1000
    out = ds.sql("select country, count(*) as n from data group by country order by country")
    assert out["n"].sum() == 60_000


def test_to_parquet_and_incremental(ds, tmp_path):
    res = ds.to_parquet(str(tmp_path / "out"), partition_by=["country"], rows_per_file=20_000)
    assert res["rows"] == 60_000
    back = B.load(str(tmp_path / "out"))
    assert back.count_rows() == 60_000 and "country" in back.schema()
    state = tmp_path / "state.json"
    assert len(ds.new_files(state)) == 6
    ds.commit_files(state)
    assert ds.new_files(state) == []


def test_csv_streaming(tmp_path):
    d = tmp_path / "csv"
    d.mkdir()
    for i in range(2):
        pl.DataFrame({"id": range(i * 5000, (i + 1) * 5000), "v": np.linspace(0, 1, 5000), "s": ["a"] * 5000}).write_csv(d / f"c{i}.csv")
    cds = B.load(str(d))
    got = pl.concat(list(cds.batches(batch_rows=1000)))
    assert got.height == 10_000 and got["id"].dtype.is_integer() and got["v"].dtype == pl.Float64


# ── planner / executors ─────────────────────────────────────────────────────────

def test_planner(ds):
    assert B.available_backends()["local"] is True
    p = B.plan(ds, operation="map", memory_limit="1GB", workers=2)
    assert p.backend == "local" and p.workers == 2 and p.partition_bytes > 0
    assert "local" in p.summary()
    big = B.plan(total_bytes=B.parse_size("5TB"), modality="tabular", memory_limit="16GB", workers=4)
    assert big.backend in ("dask", "ray", "spark", "local") and big.reasons


def _boom(x):
    if x == 3:
        raise ValueError("bad item")
    return x * x


def test_local_executor_errors_and_retries():
    ex = B.Executor.create("local", workers=3)
    try:
        res = dict(ex.imap(_boom, range(6), retries=1, backoff=0.0))
    finally:
        ex.shutdown()
    assert res[2] == 4 and isinstance(res[3], B.TaskError)


# ── jobs ────────────────────────────────────────────────────────────────────────

class _Enrich:
    def __init__(self, flag):
        self.flag = flag

    def __call__(self, df):
        if Path(self.flag).exists() and df["id"].min() >= 40_000:
            raise RuntimeError("worker lost")
        return df.with_columns((pl.col("amount") * 2).alias("amount2"))


@pytest.mark.parametrize("backend", ["local", "dask"])
def test_job_crash_and_resume(ds, tmp_path, backend):
    if backend == "dask":
        pytest.importorskip("distributed")
    flag = tmp_path / "crash.flag"
    flag.write_text("1")
    out = str(tmp_path / f"job_{backend}")
    fn = _Enrich(str(flag))
    with pytest.raises(B.JobFailed) as e:
        B.Job("enrich", ds, fn, out, backend=backend, workers=2, partition_size="60KB", retries=0).run()
    done_first = e.value.report.completed
    assert 0 < done_first < e.value.report.partitions
    flag.unlink()
    rep = B.Job("enrich", ds, fn, out, backend=backend, workers=2, partition_size="60KB").run()
    assert rep.status == "succeeded" and rep.completed == rep.partitions
    started = B.Job.events(out).filter(pl.col("event") == "started")
    assert started["resumed"].to_list()[-1] == done_first          # completed partitions were not redone
    res = B.job_output(out).collect()
    assert res.height == 60_000 and np.allclose(res["amount2"], res["amount"] * 2)
    assert json.loads((Path(out) / "_job" / "manifest.json").read_text())["dataset"]["fingerprint"] == ds.fingerprint()


def _picky(df):
    if (df["amount"] > 300).any():
        raise ValueError("amount out of range")
    return df


def test_job_dead_letters_gates_and_input_changes(ds, tmp_path):
    small = ds.subset(ds.files[:2])
    rep = B.Job("dlq", small, _picky, str(tmp_path / "dlq"), on_error="dead_letter", partition_size="1MB", min_split=64).run()
    truth = sum(int((pl.read_parquet(f.path)["amount"] > 300).sum()) for f in small.files)
    assert truth > 0 and rep.dead_letters >= truth
    dl = B.Job.dead_letters(str(tmp_path / "dlq"))
    assert dl.height == rep.dead_letters
    assert B.job_output(str(tmp_path / "dlq")).collect().height == 20_000 - rep.dead_letters

    with pytest.raises(B.JobFailed):
        B.Job("gate", small, lambda d: d, str(tmp_path / "gate"), gates=[lambda d: d.height < 10]).run()

    # an input file changes -> only its partition runs again
    lake_copy = tmp_path / "lake"
    shutil.copytree(Path(ds.files[0].path).parents[1], lake_copy)
    ds2 = B.load(str(lake_copy))
    out = str(tmp_path / "incr")
    B.Job("incr", ds2, lambda d: d, out, partition_size="2MB").run()
    p = Path(ds2.files[0].path)
    os.utime(p, (p.stat().st_atime + 100, p.stat().st_mtime + 100))
    B.Job("incr", B.load(str(lake_copy)), lambda d: d, out, partition_size="2MB").run()
    todo = B.Job.events(out).filter(pl.col("event") == "started")["todo"].to_list()
    assert todo[-1] == 1


# ── pipelines ───────────────────────────────────────────────────────────────────

def test_aggregate_exact(ds):
    agg = B.aggregate(ds, by="country", columns=["amount"], backend="local", partition_size="60KB").sort("country")
    ref = pl.concat(list(ds.batches())).group_by("country").agg(pl.col("amount").mean().alias("m"), pl.col("amount").std().alias("s"),
                                                                pl.len().alias("n")).sort("country")
    assert np.allclose(agg["amount_mean"], ref["m"]) and np.allclose(agg["amount_std"], ref["s"])


def test_transform_cache_and_join(ds, tmp_path):
    def f(d):
        return d.with_columns(pl.col("amount").log1p().alias("la"))
    B.transform(ds, f, str(tmp_path / "t1"), cache=str(tmp_path / "cache"), name="tf", backend="local")
    n_cached = len(list((tmp_path / "cache").rglob("*.parquet")))
    assert n_cached > 0
    B.transform(ds, f, str(tmp_path / "t2"), cache=str(tmp_path / "cache"), name="tf", backend="local")
    assert len(list((tmp_path / "cache").rglob("*.parquet"))) == n_cached       # second run served from cache
    assert B.job_output(str(tmp_path / "t2")).collect().height == 60_000
    small = ds.subset(ds.files[:1])
    j = B.join(small, small, on="id")
    assert j.height == 10_000 and "amount_right" in j.columns


def test_process_media_and_index(tmp_path):
    from PIL import Image
    d = tmp_path / "imgs"
    d.mkdir()
    rng = np.random.default_rng(0)
    for i in range(8):
        Image.fromarray(rng.integers(0, 255, (32, 32, 3), dtype=np.uint8)).save(d / f"i{i}.png")
    (d / "broken.png").write_bytes(b"not an image")
    mds = B.load(str(d))
    assert mds.modality == "image"
    rep = B.process_media(mds, str(tmp_path / "media"), backend="local", partition_size="8KB")
    assert rep.status == "succeeded"
    out = B.job_output(str(tmp_path / "media")).collect()
    assert out.height == 9 and out["error"].is_not_null().sum() == 1
    idx = B.build_index(str(tmp_path / "media"))
    ok = out.filter(pl.col("error").is_null())
    hit = idx.search(ok["embedding"][0].to_list(), 1)[0]
    assert len(idx) == 8 and hit[0] == ok["path"][0] and hit[1] > 0.99


# ── training ────────────────────────────────────────────────────────────────────

def test_incremental_trainer_and_cv(ds, tmp_path):
    tr = B.IncrementalTrainer(target="country", features=["amount", "id"], batch_rows=10_000,
                              checkpoint=str(tmp_path / "inc.pkl")).fit(ds)
    assert tr.history_ and (tmp_path / "inc.pkl").exists()
    assert len(tr.predict(ds.sample(100))) == 100
    from sklearn.datasets import make_classification
    from sklearn.linear_model import LogisticRegression
    X, y = make_classification(600, 6, random_state=0)
    cv = B.distributed_cv(lambda: LogisticRegression(max_iter=300), X, y, folds=3, backend="local")
    assert cv["mean"] > 0.7 and len(cv["scores"]) == 3
    cmd = B.torchrun_command("train.py", nproc_per_node=2)
    assert cmd[0] == "torchrun" and "--nproc_per_node=2" in cmd and cmd[-1] == "train.py"
    shards = [B.shard_dataset(ds, rank=r, world_size=3) for r in range(3)]
    assert sorted(f.path for s in shards for f in s.files) == sorted(f.path for f in ds.files)


def test_distributed_search():
    pytest.importorskip("optuna")
    from sklearn.datasets import make_classification
    from sklearn.linear_model import LogisticRegression
    X, y = make_classification(400, 5, random_state=0)
    res = B.distributed_search(lambda C: LogisticRegression(C=C, max_iter=300), {"C": (1e-3, 10.0, "log")}, X, y, trials=4, parallel=2)
    assert 1e-3 <= res["best_params"]["C"] <= 10 and res["best_score"] > 0.6


# ── catalog / governance ────────────────────────────────────────────────────────

def test_catalog_versions_lineage_grants(ds, tmp_path):
    pytest.importorskip("sqlalchemy")
    cat = B.Catalog(str(tmp_path / "cat.db"))
    v1 = cat.register("events", ds, owner="data-eng", tags=["sales"])
    assert v1["version"] == 1 and v1["rows"] == 60_000
    assert cat.register("events", ds)["version"] == 1                  # same fingerprint: no new version
    assert len(cat.snapshot("events", 1).files) == 6
    cat.add_lineage("clean", inputs=["events"], job="clean")
    cat.add_lineage("report", inputs=["clean"], job="report")
    assert cat.upstream("report") == ["clean", "events"] and cat.downstream("events") == ["clean", "report"]
    cat.grant("events", "analyst", "read")
    assert cat.can("analyst", "events", "read") and not cat.can("analyst", "events", "write")
    with pytest.raises(PermissionError):
        cat.require("analyst", "events", "write")
    assert cat.search("sales").height == 1


def test_encryption_roundtrip(tmp_path, monkeypatch):
    pytest.importorskip("cryptography")
    src = tmp_path / "a.bin"
    src.write_bytes(os.urandom(100_000))
    monkeypatch.setenv("MLP_TEST_KEY", B.generate_key())
    B.encrypt_file(src, tmp_path / "a.enc", key_ref="env://MLP_TEST_KEY", chunk=30_000)
    assert (tmp_path / "a.enc").read_bytes()[:7] == b"MLPENC1"
    B.decrypt_file(tmp_path / "a.enc", tmp_path / "a.out", key_ref="env://MLP_TEST_KEY")
    assert (tmp_path / "a.out").read_bytes() == src.read_bytes()


def test_pii_masker():
    df = pl.DataFrame({"note": ["mail raj@x.com or +91 98765 43210", "card 4111 1111 1111 1111", "aadhaar 2345 6789 0123",
                                "ip 10.0.0.1 ssn 123-45-6789", "nothing"], "n": [1, 2, 3, 4, 5]})
    m = B.PIIMasker()
    assert m.scan(df) == {"note": {"email": 1, "card": 1, "aadhaar": 1, "ssn": 1, "ip": 1, "phone": 1}}
    assert m(df)["note"].to_list() == ["mail <email> or <phone>", "card <card>", "aadhaar <aadhaar>", "ip <ip> ssn <ssn>", "nothing"]
    h1 = B.PIIMasker(mode="hash", salt="s")(df)["note"][0]
    assert h1.startswith("mail <email:") and h1 == B.PIIMasker(mode="hash", salt="s")(df)["note"][0]


def test_quota_and_policy(ds, tmp_path):
    q = B.TenantQuota(max_bytes_per_job={"acme": "1KB"}, max_workers={"acme": 2})
    with pytest.raises(B.QuotaExceeded):
        B.Job("q", ds, lambda d: d, str(tmp_path / "q"), tenant="acme", quota=q).run()
    with pytest.raises(B.QuotaExceeded):
        q.check_job("acme", bytes_=10, workers=8)
    pol = B.Policy([B.Rule("deny", "export", tags=("pii",), reason="PII stays in the lake")])
    with pytest.raises(PermissionError, match="PII"):
        pol.check("export", dataset_tags=["pii"])
    assert pol.check("export", dataset_tags=["public"]) and pol.check("read", dataset_tags=["pii"])


# ── observability / workflow / deployment / benchmark / auto ────────────────────

def test_job_monitor(ds, tmp_path):
    mon = B.JobMonitor("enrich", cost_per_core_hour=0.05, sample_every=0.1)
    B.Job("enrich", ds, lambda d: d, str(tmp_path / "o"), partition_size="60KB", monitor=mon, workers=2, backend="local").run()
    m = mon.metrics()
    assert m["partitions_done"] > 6 and m["rows_per_s"] > 0
    assert 'mlpilot_job_partitions_total{job="enrich"}' in mon.prometheus()
    html = mon.dashboard(tmp_path / "dash.html").read_text(encoding="utf-8")
    assert "enrich" in html


def test_workflow(tmp_path):
    calls = {"n": 0}

    def flaky(r):
        calls["n"] += 1
        if calls["n"] < 2:
            raise RuntimeError("transient")
        return "ok"
    wf = B.Workflow("daily")
    wf.task("ingest", lambda r: {"parts": [1, 2, 3]})
    wf.map("embed", lambda item, r: item * 10, over=lambda r: r["ingest"]["parts"], after=["ingest"])
    wf.task("flaky", flaky, after=["ingest"], retries=2)
    wf.task("report", lambda r: {"emb": r["embed"], "f": r["flaky"]}, after=["embed", "flaky"])
    st = wf.run(tmp_path / "run", workers=2)
    assert st["status"] == "succeeded" and st["tasks"]["report"]["result"] == {"emb": [10, 20, 30], "f": "ok"}
    assert st["tasks"]["flaky"]["attempts"] == 2
    assert wf.run(tmp_path / "run")["tasks"]["report"]["status"] == "done"          # resumed, nothing re-run
    import datetime as dt
    start = dt.datetime(2026, 12, 1, 9, 20, tzinfo=dt.timezone.utc)
    assert wf.next_runs("@daily", n=1, start=start)[0] == dt.datetime(2026, 12, 2, tzinfo=dt.timezone.utc)
    af = Path(wf.to_airflow(tmp_path / "dag.py")).read_text()
    assert "PythonOperator" in af and "'report'" in af
    assert "dag" in Path(wf.to_argo(tmp_path / "wf.yaml")).read_text().lower()
    bad = B.Workflow("cyc")
    bad.task("a", lambda r: 1, after=["b"])
    bad.task("b", lambda r: 1, after=["a"])
    with pytest.raises(ValueError):
        bad.validate()
    gpu = B.Workflow("gpu")                                  # default pool has no GPU: refuse up front instead of blocking
    gpu.task("train", lambda r: 1, resources={"gpu": 1})
    with pytest.raises(ValueError, match="pool"):
        gpu.run(tmp_path / "gpu")


def test_render_kubernetes(tmp_path):
    yaml = pytest.importorskip("yaml")
    files = B.render_kubernetes(tmp_path / "k8s", engine="dask", gpu_workers=1, tenant="acme")
    names = {p.name for p in files}
    assert {"namespace.yaml", "control-plane.yaml", "dask-cluster.yaml", "kustomization.yaml"} <= names
    docs = list(yaml.safe_load_all((tmp_path / "k8s" / "dask-cluster.yaml").read_text()))
    assert any(d and d.get("kind") == "Deployment" for d in docs)
    ray = B.render_kubernetes(tmp_path / "k8s_ray", engine="ray")
    assert "ray-cluster.yaml" in {p.name for p in ray}
    assert "control_plane" in B.aws_reference()


def test_benchmark(tmp_path):
    info = B.generate(tmp_path / "bench", size="3MB", file_size="1MB")
    assert info["files"] >= 2 and info["bytes"] >= 3_000_000
    res = B.run_benchmark(tmp_path / "bench", backends=("local",), workers=(1, 2), inject_failure=True,
                          out_dir=str(tmp_path / "bench_out"), partition_size="1MB", cost_per_core_hour=0.05)
    assert res.height == 2 and res["correct"].all() and res["recovery_s"].is_not_null().all()
    assert B.checksum(pl.DataFrame({"a": [1, 2]})) == B.checksum(pl.DataFrame({"a": [2, 1]}))


def test_auto_pipeline(ds, tmp_path):
    rep = B.AutoPipeline(memory_limit="1GB", work_dir=str(tmp_path / "work"), sample_rows=5_000).analyze(ds)
    assert rep.plan.backend == "local" and rep.profile.height == 5
    assert rep.schema_changes.height >= 1 and rep.quality is not None
    text = rep.summary()
    assert "likely unique keys: id" in text and "schema changed" in text


@pytest.mark.skipif(not os.environ.get("MLP_TEST_RAY"), reason="Ray start-up is slow; set MLP_TEST_RAY=1")
def test_ray_executor(ds, tmp_path):
    pytest.importorskip("ray")
    rep = B.Job("ray", ds, lambda d: d, str(tmp_path / "ray"), backend="ray", workers=2, partition_size="60KB").run()
    assert rep.status == "succeeded" and rep.rows_out == 60_000
