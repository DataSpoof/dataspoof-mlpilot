"""mlpilot.mci (profiling, computation elimination, estimates, goal planning) and the training guards."""

import time

import numpy as np
import polars as pl
import pytest

import mlpilot as ac
import mlpilot.mci as mci


@pytest.fixture(scope="module")
def churn():
    from mlpilot.hub.demo import churn_frame
    return churn_frame(3000, 1).drop("customer_id")


# ── profiler ──────────────────────────────────────────────────────────────────
def test_profiler_classifies_and_advises(tmp_path):
    prof = mci.Profiler("t")
    big = tmp_path / "big.bin"
    with prof.stage("write"):
        big.write_bytes(np.random.default_rng(0).bytes(30_000_000))
    with prof.stage("loop", rows=1000):
        sum(i * i for i in range(2_000_000))
    with prof.stage("wait"):
        time.sleep(0.25)
    with prof.stage("tiny"):
        pass
    rep = prof.report()
    kinds = {s.name: s.kind for s in rep.stages}
    assert kinds["loop"] in ("single-core", "cpu-bound") and kinds["wait"] == "waiting" and kinds["tiny"] == "short"
    assert rep.bottleneck.name in ("loop", "wait", "write")
    assert rep.advice() and "takes" in rep.summary()
    d = rep.to_dict()
    assert d["bottleneck"] and {s["name"] for s in d["stages"]} == {"write", "loop", "wait", "tiny"}
    hot = mci.Profiler("f", functions=True)
    with hot.stage("loop"):
        sorted(np.random.default_rng(0).random(200_000).tolist())
    assert hot.report().stages[0].hot_functions


def test_profile_pipeline(churn):
    pipe = ac.Pipeline([ac.Impute(), ac.DropDuplicates()])
    out, rep = mci.profile_pipeline(pipe, churn)
    assert len(rep.stages) == 2 and pipe.is_fitted
    assert pipe.transform(churn).height == out.height


# ── computation elimination ───────────────────────────────────────────────────
def test_cache_functions(tmp_path, churn):
    cache = mci.ComputeCache(tmp_path / "c")
    calls = {"n": 0}

    @cache.cached
    def features(df, window=3):
        calls["n"] += 1
        time.sleep(0.05)
        return df.with_columns((pl.col("tenure") * window).alias("tw"))
    a = features(churn)
    b = features(churn, window=3)                     # same arguments, spelled differently
    c = features(churn, window=4)
    d = features(churn.head(10))
    assert calls["n"] == 3 and a.equals(b) and not a.equals(c) and d.height == 10
    st = cache.stats()
    assert st["hits"] == 1 and st["misses"] == 3 and st["saved_seconds_this_session"] > 0.04 and st["entries"] == 3

    @cache.cached
    def arr(x):
        return {"mean": float(np.mean(x)), "arr": np.arange(3).tolist()}
    assert arr(np.ones(5)) == arr(np.ones(5)) == {"mean": 1.0, "arr": [0, 1, 2]}
    assert mci.fingerprint(churn) == mci.fingerprint(churn.clone()) != mci.fingerprint(churn.head(5))
    assert cache.prune(0) >= 1 and cache.stats()["entries"] == 0


def test_cache_invalidates_when_code_changes(tmp_path):
    cache = mci.ComputeCache(tmp_path / "c")
    ns: dict = {}
    exec("def f(x):\n    return x + 1\n", ns)
    k1 = cache.key_for(ns["f"], (1,))
    exec("def f(x):\n    return x + 2\n", ns)
    # exec'd functions have no source file: their bytecode identifies them
    assert cache.key_for(ns["f"], (1,)) != k1


def test_cache_reuses_pipeline_prefixes(tmp_path, churn):
    cache = mci.ComputeCache(tmp_path / "c")
    base = [ac.Impute(numeric="median"), ac.DropDuplicates()]
    p1 = ac.Pipeline(base + [ac.RemoveOutliers()])
    out1 = cache.fit_transform(p1, churn)
    ref = ac.Pipeline([ac.Impute(numeric="median"), ac.DropDuplicates(), ac.RemoveOutliers()]).fit_transform(churn)
    assert out1.equals(ref)
    hits0 = cache.hits
    p2 = ac.Pipeline([ac.Impute(numeric="median"), ac.DropDuplicates(), ac.RemoveOutliers()])
    out2 = cache.fit_transform(p2, churn)                # everything cached, fitted state restored
    assert out2.equals(out1) and cache.hits > hits0 and p2.is_fitted
    assert p2.transform(churn.head(50)).height == p1.transform(churn.head(50)).height
    p3 = ac.Pipeline([ac.Impute(numeric="median"), ac.DropDuplicates(), ac.Impute(numeric="mean")])   # only step 3 changed
    out3 = cache.fit_transform(p3, churn)
    assert out3.equals(ac.Pipeline([ac.Impute(numeric="median"), ac.DropDuplicates(), ac.Impute(numeric="mean")]).fit_transform(churn))


# ── estimates ─────────────────────────────────────────────────────────────────
def test_estimate_frame(tmp_path, churn):
    e = mci.estimate_frame(churn)
    assert e.rows == churn.height and e.fits and e.recommendation == "in-memory" and e.memory_bytes > 0
    big = pl.concat([churn] * 5)
    big.write_parquet(tmp_path / "a.parquet")
    big.write_csv(tmp_path / "b.csv")
    pq = mci.estimate_frame(tmp_path / "a.parquet")
    assert pq.rows == big.height and pq.disk_bytes > 0 and any("Parquet metadata" in a for a in pq.assumptions)
    csv = mci.estimate_frame(tmp_path / "b.csv")
    assert abs(csv.rows - big.height) / big.height < 0.1 and csv.dtype_savings is not None
    both = mci.estimate_frame(str(tmp_path / "*"))
    assert both.rows > pq.rows and "rows" in both.summary()


def test_estimate_training(churn):
    pytest.importorskip("torch")
    e = mci.estimate_training(churn, target="churn", architecture="mlp", epochs=10, batch_size=128, device="cpu", hourly_price=1.0)
    assert e.parameters > 1000 and e.static_bytes == e.parameters * 16 and e.activation_bytes_per_sample > 0
    assert e.seconds_range[0] <= e.seconds_range[1] and e.cost_range_usd[1] == pytest.approx(e.seconds_range[1] / 3600, abs=1e-4)
    assert e.oom_risk == "low" and e.max_batch_size > 128 and "parameters on cpu" in e.summary()


def test_learning_curve_recovers_a_power_law():
    pts = [{"rows": n, "metric": 0.9 - 0.8 * n ** -0.5, "seconds": 0.01 * n} for n in (100, 400, 1600, 6400)]
    params, p = mci.fit_curve(pts)
    assert params["a"] == pytest.approx(0.9, abs=0.01) and params["c"] == pytest.approx(0.5, abs=0.1) and p == pytest.approx(1.0, abs=0.05)
    lc = mci.LearningCurve("auc", True, pts, params, p)
    assert lc.predict(25600) == pytest.approx(0.9 - 0.8 / 160, abs=0.005)
    assert lc.rows_for(0.89) == pytest.approx(6400, rel=0.15) and lc.rows_for(0.95) is None
    lo, hi = lc.interval(25600)
    assert lo <= lc.predict(25600) <= hi


# ── goal planning ─────────────────────────────────────────────────────────────
def test_plan_goal_and_execute(churn):
    goal = mci.Goal(target="churn", threshold=0.8, budget_usd=1.0, time_limit_s=600, pilot_seconds=12, hourly_price=1.0)
    ps = mci.plan_goal(churn, goal, candidates=["linear-baseline", "gbm-cpu"])
    assert ps.task == "classification" and ps.metric == "auc" and len(ps.plans) == 2
    for p in ps.plans:
        lo, hi = p.expected_metric
        assert 0.5 < lo <= hi <= 1.0 and p.expected_seconds > 0 and p.checks["memory"] and len(p.curve["points"]) == 3
    assert ps.recommended is not None and ps.recommended.feasible and "cheapest" in ps.recommended.reasons[0]
    assert "Recommended" in ps.summary() and ps.to_dict()["recommended"] == ps.recommended.name
    res = mci.execute(ps.recommended, churn, goal)
    lo, hi = ps.recommended.expected_metric
    assert res.met_goal and lo - 0.05 <= res.actual_metric <= hi + 0.05 and res.model is not None
    strict = mci.plan_goal(churn, mci.Goal(target="churn", threshold=0.999, pilot_seconds=6), candidates=["linear-baseline"])
    assert strict.recommended is None and not strict.plans[0].feasible and "No plan" in strict.summary()


# ── training guards ───────────────────────────────────────────────────────────
@pytest.fixture(scope="module")
def seqs():
    pytest.importorskip("torch")
    rng = np.random.default_rng(1)
    X = rng.normal(size=(400, 8, 3)).astype("float32")
    return X, (X[:, :, 0].mean(1) > 0).astype(int)


def test_training_reports_data_wait_and_batch(seqs):
    import mlpilot.dl as dl
    r = dl.train(seqs, architecture="gru", epochs=2, device="cpu")
    assert {"data_wait_pct", "nonfinite_steps", "batch_size"} <= set(r.history[0]) and 0 <= r.history[0]["data_wait_pct"] <= 100


def test_out_of_memory_halves_the_batch(seqs):
    import torch

    import mlpilot.dl as dl

    class Picky(torch.nn.Module):
        def __init__(self, shape, out):
            super().__init__()
            self.f = torch.nn.Sequential(torch.nn.Flatten(), torch.nn.Linear(shape[0] * shape[1], out))

        def forward(self, x):
            if self.training and x.shape[0] > 16:
                raise torch.cuda.OutOfMemoryError("CUDA out of memory (simulated)")
            return self.f(x)
    r = dl.train(seqs, model=Picky, epochs=2, batch_size=64, device="cpu")
    assert r.history[-1]["batch_size"] == 16 and [e["batch_size"] for e in r.events if "batch" in e.get("event", "")] == [32, 16]
    with pytest.raises(torch.cuda.OutOfMemoryError):
        dl.train(seqs, model=Picky, epochs=1, batch_size=64, device="cpu", auto_batch=False)


def test_nonfinite_losses_are_skipped(seqs):
    import torch

    import mlpilot.dl as dl

    class Flaky(torch.nn.Module):
        def __init__(self, shape, out):
            super().__init__()
            self.f = torch.nn.Sequential(torch.nn.Flatten(), torch.nn.Linear(shape[0] * shape[1], out))
            self.calls = 0

        def forward(self, x):
            self.calls += 1
            y = self.f(x)
            return y * float("nan") if self.training and self.calls % 2 == 0 else y
    r = dl.train(seqs, model=Flaky, epochs=2, batch_size=32, device="cpu")
    assert r.history[0]["nonfinite_steps"] > 0 and np.isfinite(r.history[-1]["train_loss"])
    assert any("non-finite" in e["event"] for e in r.events) and any("halved" in e["event"] for e in r.events)
    assert all(torch.isfinite(p).all() for p in r.model.module.parameters())


def test_divergence_rolls_back(seqs):
    import mlpilot.dl as dl
    X, y = seqs
    flat = (X.reshape(len(X), -1), y)
    r = dl.train(flat, architecture="mlp", epochs=12, lr=80.0, optimizer="sgd", scheduler="none", grad_clip=None, patience=0, device="cpu",
                 params={"batchnorm": False})
    ev = [e["event"] for e in r.events]
    assert any("diverged" in e or "not finite" in e or "non-finite" in e for e in ev), ev
