"""MLPilot ZeroGPU / Adaptive Compute Engine: sketches, profiling, planning, every execution mode, budgets,
substitution, recovery, data reduction and the challenge harness."""

from __future__ import annotations

import json
import pickle

import numpy as np
import polars as pl
import pytest

from mlpilot.zerogpu import (
    BloomFilter,
    Engine,
    HyperLogLog,
    KLLQuantiles,
    MemoryBudgetExceeded,
    MemoryGovernor,
    StreamingFeaturizer,
    SubstitutionRequired,
    ZeroGPUModel,
    profile_data,
)
from mlpilot.zerogpu import sketches as sk
from mlpilot.zerogpu.challenge import generate_transactions
from mlpilot.zerogpu.resources import tree_rss


@pytest.fixture(scope="module")
def tx(tmp_path_factory):
    d = tmp_path_factory.mktemp("tx")
    meta = generate_transactions(d, size="2MB", chunk_rows=20_000, rows_per_file=30_000, row_group_rows=10_000, seed=3)
    return d, meta


def _engine(tmp_path, extra_mb=1500, **kw):
    kw.setdefault("measure_disk", False)
    return Engine(max_memory=int(tree_rss() + extra_mb * 1e6), max_disk="2GB", spill_dir=tmp_path / "spill", **kw)


# ------------------------------------------------------------------------------------------------ sketches
def test_sketches_rust_and_numpy_agree_and_are_accurate():
    rng = np.random.default_rng(0)
    vals = rng.integers(0, 50_000, 300_000).astype(np.uint64)
    true = len(np.unique(vals))
    h = HyperLogLog(14).update(vals)
    assert abs(h.estimate() - true) / true < 0.03
    py = sk._PyHLL(14)
    py.update(vals)
    assert py.to_bytes() == h.to_bytes()                      # same algorithm, same bytes
    a, b = HyperLogLog(12).update(vals[:150_000]), HyperLogLog(12).update(vals[150_000:])
    assert a.merge(b).to_bytes() == HyperLogLog(12).update(vals).to_bytes()
    assert pickle.loads(pickle.dumps(h)).estimate() == h.estimate()

    x = rng.normal(size=400_000)
    k = KLLQuantiles(200)
    for c in np.array_split(x, 10):
        k.update(c)
    qs = [0.01, 0.5, 0.99]
    assert np.allclose(k.quantiles(qs), np.quantile(x, qs), atol=0.08)
    assert k.retained < 2_000 and k.count == len(x)
    pk = sk._PyKLL(200)
    for c in np.array_split(x, 10):
        pk.update(c)
    assert pk.to_bytes() == k.to_bytes()
    assert KLLQuantiles.from_bytes(k.to_bytes()).quantiles(qs) == k.quantiles(qs)

    hh = rng.integers(0, 2 ** 63, 50_000).astype(np.uint64)
    bf = BloomFilter(200_000, 0.001)
    assert not bf.insert(hh).any()
    again = bf.insert(np.concatenate([hh[:500], rng.integers(0, 2 ** 63, 500).astype(np.uint64)]))
    assert again[:500].all() and again[500:].sum() <= 3
    s = pl.Series(["a", "é", None, "merchant 1", "a"])
    expected = sk.mix64(np.array([sk._fnv1a(v.encode()) for v in s.drop_nulls().to_list()], dtype=np.uint64))
    assert (sk.hash_strings(s) == expected).all()             # stable: identical to the reference FNV-1a


# ------------------------------------------------------------------------------------------------ profile & features
def test_profile_levels_roles_and_duplicates(tx):
    d, meta = tx
    m = profile_data(d, "is_fraud", level="metadata")
    assert m.rows == meta["rows"] and m.rows_exact and m.columns["amount"].kind == "numeric"
    s = profile_data(d, "is_fraud", level="sample", sample_rows=20_000)
    assert s.columns["transaction_id"].role == "identifier" and s.columns["schema_version"].role == "constant"
    assert s.columns["merchant_id"].role == "high_cardinality" and s.columns["channel"].role == "categorical"
    assert {"transaction_id", "schema_version"} <= set(s.pruned()) and "is_fraud" not in s.features()
    assert s.task == "classification" and sum(s.class_counts.values()) == meta["rows"]
    f = profile_data(d, "is_fraud", level="full")
    expected_dups = meta["rows"] - pl.read_parquet(sorted(d.glob("*.parquet"))).unique().height
    # a Bloom filter at a 0.1 % false-positive rate never misses a duplicate and over-counts by at most ~0.1 % of rows
    assert expected_dups <= f.duplicates <= expected_dups + meta["rows"] * 0.0015
    assert f.columns["amount"].distinct_method == "hll"
    assert f.sketch_memory_bytes < 5_000_000


def test_featurizer_fixed_width_and_stable(tx):
    d, _ = tx
    p = profile_data(d, "is_fraud", sample_rows=20_000)
    feat = StreamingFeaturizer(hash_dims=16).fit(p)
    df = pl.read_parquet(sorted(d.glob("*.parquet"))[0])
    X = feat.transform(df)
    assert X.shape == (df.height, feat.n_features) and X.dtype == np.float32 and np.isfinite(X).all()
    assert np.array_equal(feat.transform(df.slice(100, 50)), X[100:150])   # batch-independent encoding
    assert np.array_equal(pickle.loads(pickle.dumps(feat)).transform(df.head(20)), X[:20])


# ------------------------------------------------------------------------------------------------ planning
def test_plan_answers_eight_questions_and_compares(tx, tmp_path):
    d, _ = tx
    ps = _engine(tmp_path, workers=2).plan(d, "is_fraud", pilot_rows=8_000)
    assert len(ps.answers) == 8 and all(a for _, a in ps.answers)
    assert {"ZeroGPU", "Distributed"} <= {p.family for p in ps.plans}
    assert {"streaming", "out_of_core", "in_memory"} <= {p.mode for p in ps.plans}
    best = ps.get()
    assert best.fits and best.est_quality is not None and best.est_runtime_s > 0 and best.est_cost >= 0
    cmp = ps.compare()
    assert cmp.height == len(ps.plans) and "pilot_auc" in cmp.columns
    assert "Lowest" not in ps.summary() and "Recommended" in ps.summary()
    json.dumps(ps.to_dict(), default=str)
    assert ps.measured["pilot_process"] == "separate"


# ------------------------------------------------------------------------------------------------ execution modes
@pytest.mark.parametrize("execution,algorithm,mode", [("streaming", "sgd_logistic", "streaming"),
                                                      ("out_of_core", "xgboost_external", "out_of_core"),
                                                      ("in_memory", "hist_gbm", "in_memory")])
def test_fit_modes_within_budget(tx, tmp_path, execution, algorithm, mode):
    d, meta = tx
    eng = _engine(tmp_path, execution=execution)
    r = eng.fit(d, "is_fraud", algorithm=algorithm, pilot=False, epochs=2)
    assert r.plan.mode == mode and r.plan.algorithm == algorithm
    assert r.within_budget and r.peak_rss > 0
    assert r.metrics["auc"] > 0.6 and r.holdout_rows > 100
    assert r.rows_read >= meta["rows"] * 0.99
    if mode == "out_of_core":
        assert r.spill_peak_bytes > 0
    out = eng.predict(r, d, output=str(tmp_path / "scores.parquet"), keep=["transaction_id"])
    scores = pl.read_parquet(out)
    assert scores.height == meta["rows"] and {"prediction", "probability"} <= set(scores.columns)
    r.model.save(tmp_path / "m")
    again = ZeroGPUModel.load(tmp_path / "m")
    sample = pl.read_parquet(sorted(d.glob("*.parquet"))[0]).head(200)
    assert np.allclose(again.predict_proba(sample), r.model.predict_proba(sample))


def test_distributed_parameter_averaging(tx, tmp_path):
    d, _ = tx
    eng = _engine(tmp_path, execution="distributed", workers=2)
    r = eng.fit(d, "is_fraud", algorithm="sgd_logistic", pilot=False, epochs=2)
    assert r.plan.mode == "distributed" and r.plan.workers == 2
    assert r.metrics["auc"] > 0.6 and r.history[0]["workers"] == 2


def test_unsupervised_and_dedupe_in_training(tx, tmp_path):
    d, _ = tx
    eng = _engine(tmp_path, execution="streaming")
    r = eng.fit(d, None, task="clustering", algorithm="kmeans", pilot=False)
    assert r.plan.algorithm == "kmeans" and "inertia" in r.metrics
    r2 = _engine(tmp_path, execution="streaming").fit(d, "is_fraud", algorithm="sgd_logistic", pilot=False, dedupe=True, epochs=1)
    assert r2.duplicates_skipped > 0


# ------------------------------------------------------------------------------------------------ budgets, substitution, recovery
def test_memory_governor_stops_over_budget():
    with MemoryGovernor(1) as gov:
        import time
        time.sleep(0.15)
    assert gov.exceeded
    with pytest.raises(MemoryBudgetExceeded):
        gov.check()


def test_substitution_is_never_silent(tx, tmp_path):
    d, _ = tx
    # warm up first: the engine's first fit imports DuckDB, PyArrow's dataset module and fsspec (~60 MB), which a
    # budget measured before it would count as headroom. Then ~150 MB on top: enough for streaming SGD (~56 MB of
    # working memory), far too little for a 100-tree random forest on every row (~234 MB)
    _engine(tmp_path / "warm", execution="streaming").fit(d, "is_fraud", algorithm="sgd_logistic", pilot=False, epochs=1)
    eng = _engine(tmp_path, extra_mb=150)
    with pytest.raises(SubstitutionRequired) as exc:
        eng.fit(d, "is_fraud", algorithm="random_forest", pilot_rows=6_000)
    prop = exc.value.proposal
    assert prop.requested == "random_forest" and prop.alternatives and "does not fit" in str(exc.value)
    assert all(a["algorithm"] != "random_forest" or "sample" in a["plan"] for a in prop.alternatives)
    choice = next(a["algorithm"] for a in prop.alternatives if a["algorithm"] in ("sgd_logistic", "naive_bayes"))
    r = eng.fit(d, "is_fraud", algorithm="random_forest", approve_substitution=choice, pilot_rows=6_000)
    assert r.substitution.approved and r.substitution.approved_by and r.plan.algorithm == choice
    assert "substitution" in r.summary()


def test_crash_and_resume(tx, tmp_path):
    from mlpilot.zerogpu.engine import _InjectedFailure
    d, meta = tx
    eng = _engine(tmp_path, execution="streaming")
    with pytest.raises(_InjectedFailure):
        eng.fit(d, "is_fraud", algorithm="sgd_logistic", pilot=False, epochs=1, checkpoint_every=1,
                _fail_after_batches=2)
    assert list((tmp_path / "spill" / "checkpoints").glob("*.ckpt"))
    r = eng.fit(d, "is_fraud", algorithm="sgd_logistic", pilot=False, epochs=1, resume=True)
    assert r.resumed and r.metrics["auc"] > 0.6
    assert r.rows_read >= meta["rows"] * 0.99            # rows before the crash are counted from the checkpoint
    assert not list((tmp_path / "spill" / "checkpoints").glob("*.ckpt"))


# ------------------------------------------------------------------------------------------------ data reduction & SQL
def test_reduction_pushdown_dedupe_aggregate(tmp_path):
    from mlpilot.zerogpu import IncrementalAggregator, predicate_pushdown
    from mlpilot.zerogpu.source import as_source
    df = pl.DataFrame({"k": np.arange(40_000) % 7, "v": np.arange(40_000, dtype=np.float64)})
    df = pl.concat([df, df.head(1_000)])
    (tmp_path / "in").mkdir()
    df.write_parquet(tmp_path / "in" / "a.parquet", row_group_size=5_000)
    pd_ = predicate_pushdown(as_source(tmp_path / "in"), {"v": (">", 35_000)})
    assert pd_["row_groups"] == 9 and pd_["skipped"] == 8      # only the last original row group can hold v > 35000
    eng = _engine(tmp_path)
    for method in ("exact", "bloom"):
        rep = eng.dedupe(tmp_path / "in", str(tmp_path / f"d-{method}.parquet"), method=method)
        assert rep.duplicates == 1_000 and pl.read_parquet(tmp_path / f"d-{method}.parquet").height == 40_000
    agg = eng.aggregate(tmp_path / "in", ["k"], {"v": ["sum"], "*": ["count"]}).sort("k")
    assert agg["n"].sum() == 41_000
    sql = eng.sql("SELECT count(*) AS n FROM data WHERE v > 100", tmp_path / "in")
    assert sql["n"][0] == 39_899 + 899                     # v in 101..39999, plus duplicated v in 101..999
    # in-memory frames as `data` and as extra tables (frames aren't hashable: the inputs must not go through a set)
    small = pl.DataFrame({"k": ["a", "b", "a"]})
    joined = eng.sql("SELECT count(*) AS n FROM data JOIN t USING (k)", small, tables={"t": pl.DataFrame({"k": ["a"]})})
    assert joined["n"][0] == 2
    ia = IncrementalAggregator(tmp_path / "state", by=["k"], sums=["v"])
    assert ia.update(tmp_path / "in")["new_files"] == 1
    df.head(70).write_parquet(tmp_path / "in" / "b.parquet")
    up = ia.update(tmp_path / "in")
    assert up["new_files"] == 1 and ia.result()["count"].sum() == 41_070
    assert ia.update(tmp_path / "in")["new_files"] == 0


def test_small_files_detected_and_compacted(tmp_path):
    from mlpilot.zerogpu import compact, small_files
    from mlpilot.zerogpu.source import as_source
    d = tmp_path / "landing"
    d.mkdir()
    for i in range(70):
        pl.DataFrame({"i": np.arange(i * 100, (i + 1) * 100), "v": np.random.default_rng(i).random(100)}).write_parquet(d / f"p{i:03}.parquet")
    sf = small_files(as_source(d))
    assert sf is not None and sf["small_files"] == 70 and "compact" in sf["advice"]
    out = compact(d, str(tmp_path / "compacted"))
    assert out["files_before"] == 70 and out["files_after"] == 1 and out["rows"] == 7_000
    assert small_files(as_source(tmp_path / "compacted")) is None
    assert pl.read_parquet(tmp_path / "compacted").sort("i")["i"].to_list() == list(range(7_000))


# ------------------------------------------------------------------------------------------------ the challenge
def test_challenge_harness_reports_limits_and_recovery(tx, tmp_path):
    from mlpilot.zerogpu.challenge import run_challenge
    d, _ = tx
    res = run_challenge(d, memory="3GB", workers=2, systems=("mlpilot", "duckdb"), workloads=("aggregate", "recovery"),
                        out_dir=tmp_path / "out")
    runs = {(r["system"], r["workload"]): r for r in res["runs"]}
    assert runs[("mlpilot", "aggregate")]["status"] == "ok" and runs[("duckdb", "aggregate")]["status"] == "ok"
    assert runs[("mlpilot", "recovery")]["status"] == "crashed as injected"
    resumed = runs[("mlpilot", "recovery-resume")]
    assert resumed["status"] == "ok" and resumed["resumed"] and resumed["auc"] > 0.6
    report = (tmp_path / "out" / "REPORT.md").read_text(encoding="utf-8")
    assert "not run in this report" in report and "| mlpilot | recovery-resume | ok |" in report
    tight = run_challenge(d, memory="150MB", workers=1, systems=("pandas",), workloads=("aggregate",), out_dir=tmp_path / "o2")
    assert tight["runs"][0]["status"].startswith("out of memory")


def test_a_proposal_says_so_when_nothing_fits():
    from mlpilot.zerogpu.substitution import Substitution
    sub = Substitution(requested="random_forest", requested_label="Random forest", reason="needs ~234 MB",
                       requested_memory=500_000_000, working_budget=10_000_000, metric="auc", higher_is_better=True,
                       requested_quality=0.73, sample_rows=4779, alternatives=[], smallest_memory=386_000_000,
                       memory_limit=300_000_000)
    text = sub.summary()
    assert "no alternative fits either" in text and "raise max_memory" in text and "approve_substitution" not in text
