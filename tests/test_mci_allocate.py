"""mlpilot.mci.allocate: value of computation, the budgeted allocator, and the ledger that learns."""

import json
import math

import numpy as np
import polars as pl
import pytest

from mlpilot.mci import Action, ComputeLedger, OutcomeModel, Prediction, Utility, allocate, expected_improvement
from mlpilot.mci.allocate import _Allocator, gaussian_expectation


def _churn(n=2500, seed=0):
    rng = np.random.default_rng(seed)
    x = rng.normal(size=(n, 5))
    plan = rng.choice(["basic", "plus", "pro"], n, p=[.5, .3, .2])
    logit = 1.3 * x[:, 0] - 0.9 * x[:, 1] * x[:, 2] + 0.5 * np.sin(2 * x[:, 3]) + (plan == "basic") * 0.7 - 0.3
    y = (rng.random(n) < 1 / (1 + np.exp(-logit))).astype(int)
    return pl.DataFrame({**{f"f{i}": x[:, i] for i in range(5)}, "plan": plan, "churned": y})


FAST = ["linear", "hist_gradient_boosting"]


def test_expected_improvement_and_gaussian_expectation():
    rng = np.random.default_rng(0)
    for mu, sd, best in [(0.8, 0.05, 0.82), (0.9, 0.02, 0.85), (0.5, 0.1, 0.5)]:
        mc = np.maximum(rng.normal(mu, sd, 400_000) - best, 0).mean()
        assert expected_improvement(mu, sd, best) == pytest.approx(mc, abs=3e-4)
    assert expected_improvement(0.7, 0.0, 0.6) == pytest.approx(0.1) and expected_improvement(0.5, 0.0, 0.6) == 0.0
    assert gaussian_expectation(lambda x: x * x, 1.0, 2.0) == pytest.approx(5.0, rel=0.01)    # E[X^2] = mu^2 + sd^2
    # the value functions are kinked (max(0, ...)): the expectation must be right there
    assert gaussian_expectation(lambda x: max(0.0, x), 0.0, 1.0) == pytest.approx(1 / math.sqrt(2 * math.pi), abs=1e-6)
    assert gaussian_expectation(lambda x: max(0.0, x - 0.83), 0.8, 0.05) == pytest.approx(expected_improvement(0.8, 0.05, 0.83), rel=0.01)


def test_allocate_spends_within_budget_and_explains_itself():
    df = _churn()
    led = ComputeLedger()
    res = allocate(df, "churned", budget_usd=0.02, utility=Utility(usd_per_point=50, usd_per_hour=2), families=FAST, ledger=led)
    assert res.metric == "auc" and res.task == "binary" and res.baseline == pytest.approx(0.5)
    assert res.decisions and res.stop_reason
    assert res.validation > 0.7 and res.test > 0.7 and abs(res.validation - res.test) < 0.06
    # a running fit isn't interrupted: only the last step may take the spend past the budget
    last = res.decisions[-1].actual["seconds"] * 2 / 3600
    assert res.spent_usd - last <= res.budget_usd + 1e-9
    assert len(led.outcomes()) == len(res.decisions)
    for d in res.decisions:
        assert d.net_usd > 0 and d.reason and d.predicted["low"] <= d.predicted["high"]
        assert d.cost_usd == pytest.approx(d.value_usd + d.information_usd - d.net_usd, abs=1e-4)
    # never a smaller sample of a family after a bigger one
    seen = {}
    for d in res.decisions:
        if d.stage == "train":
            fam, pct = d.action.split(" on ")[0][6:], int(d.action.split(" on ")[1].split("%")[0])
            assert pct > seen.get(fam, 0)
            seen[fam] = pct
    preds = res.predict(df.head(20).drop("churned"))
    assert len(preds) == 20 and set(preds) <= {0, 1}
    text = res.summary()
    assert "Stopped:" in text and "test auc" in text
    json.dumps(res.to_dict(), default=str)


def test_nothing_worth_buying_when_points_are_cheap():
    res = allocate(_churn(1500), "churned", budget_usd=5.0, utility=Utility(usd_per_point=1e-5, usd_per_hour=100), families=FAST)
    assert res.decisions == [] and "worth its cost" in res.stop_reason and res.validation is None
    with pytest.raises(ValueError, match="baseline"):
        res.predict(_churn(10))


def test_a_cheap_look_is_worth_more_when_the_full_run_is_expensive():
    df = _churn(20_000)
    al = _Allocator(df, "churned", metric="auto", budget_usd=10.0, time_limit_s=None, utility=Utility(usd_per_point=100, usd_per_hour=500),
                    families=FAST, actions=None, ledger=None, seed=0, log=None)
    al.best = {"name": "x", "score": 0.80}
    al.curves[("linear", 0)] = [(al.n_train, 0.80, 4.0)]            # another family has a measured curve
    look = next(a for a in al.actions if a.name == "train hist_gradient_boosting on 10% of rows")
    full = next(a for a in al.actions if a.name == "train hist_gradient_boosting on 100% of rows")
    _, p_look, _, _ = al.predict_action(look)
    v = al.value(look, p_look)
    assert v["info"] > 0                                            # the look changes the decision about the full run
    al.done.add((full.name, 0))
    al.curves[("hist_gradient_boosting", 0)] = [(al.n_train, 0.81, 30.0)]
    assert not al._enabled(look)                                     # never a smaller sample after a bigger one
    al.curves.pop(("hist_gradient_boosting", 0))
    assert al.value(look, p_look)["info"] == 0.0                     # nothing left to decide


def test_ledger_persists_and_tolerates_a_torn_line(tmp_path):
    p = tmp_path / "ledger.jsonl"
    led = ComputeLedger(p)
    led.append({"action": {"stage": "train"}, "actual": {"seconds": 1.0, "score": 0.8, "failed": False},
                "predicted": {"seconds": 2.0}, "z": {"score": 0.5, "seconds": -2.0}, "x": np.float64(1.5)})
    with p.open("a") as fh:
        fh.write('{"torn": ')
    again = ComputeLedger(p)
    assert len(again) == 1 and again.records()[0]["x"] == 1.5
    cal = again.calibration()
    assert cal["decisions"] == 1 and cal["score_within_80"] == 1.0 and cal["seconds_within_80"] == 0.0 and cal["median_time_ratio"] == 0.5


def _rec(stage, family, ctx, prior_s, actual_s, prior_sc=0.8, actual_sc=0.8, failed=False, z=(0.0, 0.0)):
    return {"context": ctx, "action": {"stage": stage, "family": family, "bucket": "0"},
            "prior": {"score": prior_sc, "seconds": prior_s}, "predicted": {"score": prior_sc, "seconds": prior_s},
            "actual": {"score": None if failed else actual_sc, "seconds": actual_s, "failed": failed},
            "z": {} if failed else {"score": z[0], "seconds": z[1]}}


def test_outcome_model_learns_time_bias_failures_and_calibration():
    ctx = {"task": "binary", "metric": "auc", "rows": 10_000, "cols": 20, "machine": "8cpu"}
    led = ComputeLedger()
    for _ in range(12):                                             # this machine is 3x slower than the prior thinks,
        led.append(_rec("train", "hgb", ctx, 1.0, 3.0, 0.80, 0.83, z=(2.5, 0.2)))   # and the scores beat it by 0.03
    om = OutcomeModel(led)
    prior = Prediction(0.80, 0.02, 1.0, 0.5, 0.03)
    pred, info = om.adjust({"stage": "train", "family": "hgb", "bucket": "0"}, ctx, prior)
    assert 2.0 < pred.seconds < 3.0 and 0.82 < pred.score < 0.83          # learned, shrunk towards the prior
    assert info["calibration"]["score"] > 1.2                              # outcomes outside the ranges: widen them
    far = dict(ctx, rows=5_000_000, task="regression", metric="r2")
    pred_far, _ = om.adjust({"stage": "train", "family": "hgb", "bucket": "0"}, far, prior)
    assert pred_far.seconds < pred.seconds                                 # other kinds of problem count for less
    other, _ = om.adjust({"stage": "train", "family": "linear", "bucket": "0"}, ctx, prior)
    assert other.seconds == pytest.approx(1.0)                             # another family learns nothing from these
    stalled = ComputeLedger.from_records([_rec("train", "rf", ctx, 1.0, 1.0)] * 5 + [_rec("train", "rf", ctx, 1.0, 180.0)])
    st, _ = OutcomeModel(stalled).adjust({"stage": "train", "family": "rf", "bucket": "0"}, ctx, prior)
    assert st.seconds < 2.0                                                # one stall doesn't make every later run look slow
    for _ in range(6):
        led.append(_rec("tune", "hgb", ctx, 1.0, 1.0, failed=True))
    pf, _ = OutcomeModel(led).adjust({"stage": "tune", "family": "hgb", "bucket": "0"}, ctx, Prediction(0.8, 0.01, 1.0, 0.5, 0.03))
    assert pf.p_fail > 0.3


def test_a_second_run_learns_from_the_first(tmp_path):
    df = _churn(3000)
    p = tmp_path / "l.jsonl"
    first = allocate(df, "churned", ledger=str(p), budget_usd=0.02, utility=Utility(usd_per_point=50, usd_per_hour=2), families=FAST)
    led = ComputeLedger(p)                                   # read back from disk, as the next run would
    assert len(led.outcomes()) == len(first.decisions) == led.calibration()["decisions"]
    rec = led.outcomes()[0]
    key = {k: rec["action"][k] for k in ("stage", "family", "bucket")}
    prior = Prediction(rec["prior"]["score"], rec["prior"]["score_sd"], rec["prior"]["seconds"], rec["prior"]["seconds_logsd"])
    pred, info = OutcomeModel(led).adjust(key, rec["context"], prior)
    assert info["similar"] > 0.9 and "time_factor" in info and "score_bias" in info
    ratio = rec["actual"]["seconds"] / rec["prior"]["seconds"]
    moved = pred.seconds / prior.seconds
    assert (moved - 1) * (ratio - 1) >= 0                     # corrected towards what happened, not away


def test_custom_steps_are_kept_only_when_they_help():
    df = _churn(3000)
    signal = df["churned"].to_numpy() * 2.0 + np.random.default_rng(1).normal(0, 0.3, df.height)
    df = df.with_columns(pl.Series("hint_src", signal))

    def add_hint(frame):        # a feature step: a sharper version of a column the models already see
        return frame.with_columns((pl.col("hint_src") * 3).alias("hint"))

    def drop_target(frame):
        return frame.drop("churned")

    res = allocate(df.drop("hint_src").with_columns(pl.Series("hint_src", signal)), "churned", budget_usd=0.05,
                   utility=Utility(usd_per_point=500, usd_per_hour=20), families=["linear"],
                   actions=[Action("hint feature", "features", transform=add_hint, prior_gain=(0.01, 0.02)),
                            Action("bad step", "data", transform=drop_target, prior_gain=(0.01, 0.02))])
    by = {d.action: d for d in res.decisions}
    assert by["bad step"].actual["failed"] and "target" in by["bad step"].actual["error"]
    assert "hint feature" in by
    out = res.predict(df.head(5).drop("churned"))
    assert len(out) == 5


def test_custom_model_and_regression_with_rmse():
    rng = np.random.default_rng(3)
    x = rng.normal(size=(2500, 4))
    df = pl.DataFrame({**{f"x{i}": x[:, i] for i in range(4)}, "y": 3 * x[:, 0] - 2 * x[:, 1] ** 2 + rng.normal(0, 0.5, 2500)})

    class Mean:
        def fit(self, d):
            self.m = d["y"].mean()
            return self

        def predict(self, d):
            return np.full(d.height, self.m)

    res = allocate(df, "y", metric="rmse", budget_usd=0.05, utility=Utility(usd_per_point=50, usd_per_hour=0.01), families=["linear"],
                   actions=[Action("mean model", "train", fit=lambda d: Mean().fit(d), prior_gain=(0.05, 0.05), prior_seconds=0.01)])
    assert res.metric == "rmse" and res.test < res.baseline                # an error: lower is better
    lows = [d.predicted["low"] for d in res.decisions]
    assert all(lo >= 0 for lo in lows)
    assert any(d.action == "mean model" for d in res.decisions)


def test_errors_are_clear():
    df = _churn(500)
    with pytest.raises(ValueError, match="budget_usd or time_limit_s"):
        allocate(df, "churned")
    with pytest.raises(ValueError, match="No column"):
        allocate(df, "nope", budget_usd=1)
    with pytest.raises(ValueError, match="Unknown model families"):
        allocate(df, "churned", budget_usd=1, families=["quantum"])
    reg = pl.DataFrame({"x": np.arange(500.0), "y": np.arange(500.0) * 2})
    with pytest.raises(ValueError, match="binary"):
        allocate(reg, "y", metric="auc", budget_usd=1)
    with pytest.raises(ValueError, match="Too few rows"):
        allocate(df.head(100), "churned", budget_usd=1)


def _seasonal(n=3000, seed=4):
    import datetime as dt
    rng = np.random.default_rng(seed)
    days = [dt.date(2024, 1, 1) + dt.timedelta(days=int(d)) for d in rng.integers(0, 730, n)]
    winter = np.array([d.month in (11, 12, 1, 2) for d in days])
    x = rng.normal(size=n)
    y = ((0.6 * x + 2.2 * winter + rng.normal(0, 0.6, n)) > 1.1).astype(int)
    return pl.DataFrame({"x": x, "signup": days, "y": y})


def test_the_chosen_model_saves_as_an_mlpilot_model_with_its_steps(tmp_path):
    from mlpilot import load_model
    from mlpilot.features import DateTimeFeatures
    df = _seasonal()
    res = allocate(df, "y", budget_usd=0.05, utility=Utility(usd_per_point=500, usd_per_hour=0.5), families=["linear"],
                   actions=[Action("month and season", "features", transform=DateTimeFeatures(), prior_gain=(0.05, 0.03))])
    assert "month and season" in res.kept_steps                # the season is what matters: the date parts were kept
    assert res.exportable is None
    path = res.save(tmp_path / "model")
    m = load_model(path)
    raw = df.drop("y").head(50)
    assert m.predict(raw).to_list() == res.predict(raw)         # the saved model replays the kept step itself
    json.dumps(res.to_dict())                                    # plain JSON: what the Hub stores (no model, no pipeline)
    manifest = json.loads((tmp_path / "model" / "manifest.json").read_text())
    assert manifest["allocation"]["kept_steps"] == ["month and season"] and manifest["metric"] == "roc_auc"
    assert abs(m.evaluate(df.tail(600))["roc_auc"] - res.test) < 0.1


def test_what_cannot_be_saved_says_why(tmp_path):
    df = _seasonal()

    def season(frame):                                          # helpful, but a plain function
        return frame.with_columns(pl.col("signup").dt.month().is_in([11, 12, 1, 2]).cast(pl.Int8).alias("winter"))

    res = allocate(df, "y", budget_usd=0.05, utility=Utility(usd_per_point=500, usd_per_hour=0.5), families=["linear"],
                   actions=[Action("winter flag", "features", transform=season, prior_gain=(0.05, 0.03))])
    assert "winter flag" in res.kept_steps and "plain function" in res.exportable
    with pytest.raises(ValueError, match="plain function"):
        res.save(tmp_path / "m")
    assert len(res.predict(df.drop("y").head(3))) == 3          # it still predicts in this session
    nothing = allocate(_churn(1500), "churned", budget_usd=5.0, utility=Utility(usd_per_point=1e-5, usd_per_hour=100), families=FAST)
    assert "baseline" in nothing.exportable


def test_a_full_run_is_worth_the_tuning_it_unlocks():
    df = _churn(20_000)

    def make(budget):
        al = _Allocator(df, "churned", metric="auto", budget_usd=budget, time_limit_s=None, utility=Utility(usd_per_point=200, usd_per_hour=20),
                        families=FAST, actions=None, ledger=None, seed=0, log=None)
        al.best = {"name": "x", "score": 0.80}
        al.curves[("hist_gradient_boosting", 0)] = [(al._rows(0.3), 0.81, 0.5)]
        return al
    al = make(1.0)
    full = next(a for a in al.actions if a.name == "train hist_gradient_boosting on 100% of rows")
    _, p, _, _ = al.predict_action(full)
    v = al.value(full, p)
    assert v["option"] > 0 and v["info"] >= v["option"] and v["net"] == pytest.approx(v["value"] + v["info"] - v["cost"])
    tight = make(p.mean_seconds * al.price_s * 1.05)            # just enough for the full run: nothing left to tune with
    assert tight.value(full, p)["option"] == 0.0
    al.done.add(("tune hist_gradient_boosting (round 1)", 0))    # already tuned: nothing to unlock
    assert al.value(full, p)["option"] == 0.0
